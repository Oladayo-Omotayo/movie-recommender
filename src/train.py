"""Movie recommender on MovieLens ml-latest-small.

Compares four approaches honestly on the same per-user 80/20 train/test split:

1. Popularity baseline   - shrunk movie-mean rating; most-rated movies ranked first
2. User-based CF         - cosine similarity between users (top-30 neighbours)
3. Item-item CF          - cosine similarity between movies (top-30 neighbours)

Both CF models use significance weighting (similarities from few co-raters are
down-weighted) and shrink predictions towards the shrunk movie mean when
neighbour support is weak. Without this, a single neighbour can saturate a
prediction and ranking degenerates into arbitrary ties.
4. Matrix factorisation  - TruncatedSVD (50 components) on user-centred ratings

Evaluation: RMSE / MAE on held-out ratings, plus Precision@10, Recall@10 and
NDCG@10 where a held-out rating >= 4.0 counts as relevant. Ranking candidates
are movies with at least 5 training ratings, excluding movies the user already
rated in training.

Run from the repository root:

    python src/train.py

Outputs: figures/*.svg, results/metrics.json,
results/example_recommendations.csv, and a printed summary. The dataset is
downloaded automatically into data/ (git-ignored) if missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import ensure_data  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
RANDOM_STATE = 42
TOP_K_NEIGHBOURS = 30
SVD_COMPONENTS = 50
MIN_TRAIN_RATINGS_FOR_CANDIDATE = 5
RELEVANCE_THRESHOLD = 4.0
K = 10

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})


# --------------------------------------------------------------------------- #
# Data and split
# --------------------------------------------------------------------------- #
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = ensure_data()
    ratings = pd.read_csv(data_dir / "ratings.csv")
    movies = pd.read_csv(data_dir / "movies.csv")
    return ratings, movies


def per_user_split(ratings: pd.DataFrame, test_frac: float = 0.2):
    """Random 80/20 split within each user, so every user is in training.

    This is a random (not temporal) split: it measures rating prediction /
    ranking for known users, not forecasting future behaviour.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    test_idx: list[int] = []
    for _, group in ratings.groupby("userId"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_frac)))
        test_idx.extend(idx[:n_test].tolist())
    test = ratings.loc[sorted(test_idx)].reset_index(drop=True)
    train = ratings.drop(index=test_idx).reset_index(drop=True)
    return train, test


# --------------------------------------------------------------------------- #
# Models — each returns (predicted-rating matrix, ranking-score matrix, coverage)
# Rows = users, columns = movies, both in the order of the id lists passed in.
# --------------------------------------------------------------------------- #
def build_train_matrix(train, user_ids, movie_ids):
    user_pos = {u: i for i, u in enumerate(user_ids)}
    movie_pos = {m: i for i, m in enumerate(movie_ids)}
    matrix = np.zeros((len(user_ids), len(movie_ids)), dtype=np.float32)
    rows = train["userId"].map(user_pos).to_numpy()
    cols = train["movieId"].map(movie_pos).to_numpy()
    matrix[rows, cols] = train["rating"].to_numpy(dtype=np.float32)
    return matrix


def topk_positive_similarity(sim: np.ndarray, k: int) -> np.ndarray:
    """Zero the diagonal and keep only the k largest positive similarities."""
    np.fill_diagonal(sim, 0.0)
    if sim.shape[1] > k:
        threshold = np.partition(sim, -k, axis=1)[:, -k][:, None]
        sim = np.where(sim >= threshold, sim, 0.0)
    return np.maximum(sim, 0.0)


def blend_cf(numerator, denominator, user_mean, fallback_pred, beta):
    """CF prediction shrunk towards the fallback when neighbour support is weak."""
    covered = denominator > 1e-9
    raw = user_mean[:, None] + numerator / np.maximum(denominator, 1e-9)
    weight = denominator / (denominator + beta)
    pred = weight * raw + (1.0 - weight) * fallback_pred
    pred = np.where(covered, pred, fallback_pred)
    return pred.astype(np.float32), covered


def popularity_model(matrix, user_mean, global_mean):
    observed = matrix > 0
    counts = observed.sum(axis=0).astype(np.float64)
    sums = matrix.sum(axis=0, dtype=np.float64)
    # Shrink movie means towards the global mean (prior weight = 10 ratings)
    shrunk_mean = (sums + 10 * global_mean) / (counts + 10)
    pred = np.broadcast_to(shrunk_mean, matrix.shape).astype(np.float32).copy()
    # Rank purely by how many training ratings a movie has (tiny mean tie-break)
    rank_score = np.broadcast_to(
        counts + shrunk_mean / 100.0, matrix.shape
    ).astype(np.float32).copy()
    coverage = np.ones_like(matrix, dtype=bool)
    return pred, rank_score, coverage, counts, shrunk_mean


def user_cf_model(centred, observed, user_mean, fallback_pred):
    norms = np.linalg.norm(centred, axis=1, keepdims=True)
    normed = centred / np.maximum(norms, 1e-9)
    sim = (normed @ normed.T).astype(np.float32)
    # Significance weighting: full weight only at >= 50 co-rated movies
    co_rated = observed.astype(np.float32) @ observed.astype(np.float32).T
    sim *= np.minimum(co_rated, 50.0) / 50.0
    sim = topk_positive_similarity(sim, TOP_K_NEIGHBOURS)
    numerator = sim @ centred
    denominator = np.abs(sim) @ observed.astype(np.float32)
    pred, covered = blend_cf(numerator, denominator, user_mean, fallback_pred,
                             beta=0.5)
    return pred, pred, covered


def item_cf_model(centred, observed, user_mean, fallback_pred):
    item_vectors = centred.T  # movies x users
    norms = np.linalg.norm(item_vectors, axis=1, keepdims=True)
    normed = (item_vectors / np.maximum(norms, 1e-9)).astype(np.float32)

    # Top-30 neighbour similarities, computed in blocks to bound memory
    observed_items = observed.T.astype(np.float32)  # movies x users
    n_movies = normed.shape[0]
    rows, cols, values = [], [], []
    block = 512
    for start in range(0, n_movies, block):
        end = min(start + block, n_movies)
        sim_block = normed[start:end] @ normed.T
        # Significance weighting: full weight only at >= 10 co-raters
        co_raters = observed_items[start:end] @ observed_items.T
        sim_block *= np.minimum(co_raters, 10.0) / 10.0
        for i in range(end - start):
            sim_block[i, start + i] = 0.0  # self-similarity
        top = np.argpartition(-sim_block, TOP_K_NEIGHBOURS, axis=1)[
            :, :TOP_K_NEIGHBOURS
        ]
        for i in range(end - start):
            neighbours = top[i]
            weights = sim_block[i, neighbours]
            keep = weights > 0
            rows.extend([start + i] * int(keep.sum()))
            cols.extend(neighbours[keep].tolist())
            values.extend(weights[keep].tolist())
    sim = sparse.csr_matrix(
        (values, (rows, cols)), shape=(n_movies, n_movies), dtype=np.float32
    )

    numerator = (sim @ centred.T).T
    denominator = (np.abs(sim) @ observed.astype(np.float32).T).T
    numerator = np.asarray(numerator, dtype=np.float32)
    denominator = np.asarray(denominator, dtype=np.float32)
    pred, covered = blend_cf(numerator, denominator, user_mean, fallback_pred,
                             beta=0.3)
    return pred, pred, covered


def svd_model(centred, user_mean):
    svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_STATE)
    user_factors = svd.fit_transform(centred)  # includes singular values
    reconstructed = user_factors @ svd.components_ + user_mean[:, None]
    pred = reconstructed.astype(np.float32)
    coverage = np.ones_like(pred, dtype=bool)
    explained = float(svd.explained_variance_ratio_.sum())
    return pred, pred, coverage, explained


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def rating_metrics(pred, coverage, test, user_pos, movie_pos):
    rows = test["userId"].map(user_pos).to_numpy()
    cols = test["movieId"].map(movie_pos).to_numpy()
    predicted = np.clip(pred[rows, cols], 0.5, 5.0)
    actual = test["rating"].to_numpy(dtype=np.float64)
    errors = predicted - actual
    return {
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
        "test_coverage_pct": float(100 * coverage[rows, cols].mean()),
    }


def ranking_metrics(rank_score, observed, candidate_mask, test, user_pos, movie_pos):
    relevant: dict[int, set[int]] = {}
    for user_id, movie_id, rating in zip(
        test["userId"], test["movieId"], test["rating"]
    ):
        if rating >= RELEVANCE_THRESHOLD:
            relevant.setdefault(user_pos[user_id], set()).add(movie_pos[movie_id])

    scores = rank_score.copy()
    scores[observed] = -np.inf
    scores[:, ~candidate_mask] = -np.inf

    precisions, recalls, ndcgs, recommended_counts = [], [], [], []
    recommended_union: set[int] = set()
    train_counts = observed.sum(axis=0)
    for user_row, relevant_movies in relevant.items():
        top = np.argpartition(-scores[user_row], K)[:K]
        top = top[np.argsort(-scores[user_row][top])]
        hits = np.array([m in relevant_movies for m in top], dtype=float)
        precisions.append(hits.sum() / K)
        recalls.append(hits.sum() / len(relevant_movies))
        discounts = 1.0 / np.log2(np.arange(2, K + 2))
        ideal_hits = min(len(relevant_movies), K)
        ideal = discounts[:ideal_hits].sum()
        ndcgs.append(float((hits * discounts).sum() / ideal) if ideal else 0.0)
        recommended_union.update(top.tolist())
        recommended_counts.extend(train_counts[top].tolist())

    return {
        f"precision_at_{K}": float(np.mean(precisions)),
        f"recall_at_{K}": float(np.mean(recalls)),
        f"ndcg_at_{K}": float(np.mean(ndcgs)),
        "users_evaluated": int(len(relevant)),
        "catalog_coverage_pct": float(
            100 * len(recommended_union) / candidate_mask.sum()
        ),
        "mean_train_ratings_of_recommended": float(np.mean(recommended_counts)),
        "median_train_ratings_of_recommended": float(
            np.median(recommended_counts)
        ),
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def save_figures(ratings, movies, per_movie, results: dict) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Rating distribution
    dist = ratings["rating"].value_counts(normalize=True).sort_index() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(dist.index.astype(str), dist.values, color="#4C72B0")
    ax.set_xlabel("Rating (stars)")
    ax.set_ylabel("Share of ratings (%)")
    ax.set_title(
        f"MovieLens ratings skew positive (mean {ratings['rating'].mean():.2f} stars)"
    )
    for x, y in enumerate(dist.values):
        ax.text(x, y + 0.4, f"{y:.1f}%", ha="center", fontsize=8)
    ax.set_ylim(0, dist.max() * 1.15)
    fig.savefig(FIGURES / "rating_distribution.svg")
    plt.close(fig)

    # 2. Popularity bias: long tail + count vs mean rating
    counts_sorted = np.sort(per_movie["count"].to_numpy())[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(np.arange(1, len(counts_sorted) + 1), counts_sorted, color="#4C72B0")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Movie rank by number of ratings")
    axes[0].set_ylabel("Ratings per movie (log scale)")
    axes[0].set_title("A long tail: most movies are rarely rated")
    axes[1].scatter(
        per_movie["count"], per_movie["mean"], s=8, alpha=0.35, color="#DD8452",
        rasterized=True,  # keeps the SVG file small
    )
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Ratings per movie (log scale)")
    axes[1].set_ylabel("Mean rating (stars)")
    axes[1].set_title("Popular movies also tend to be liked")
    fig.suptitle("Popularity bias in MovieLens ml-latest-small", fontweight="bold")
    fig.savefig(FIGURES / "popularity_bias.svg")
    plt.close(fig)

    # 3. Model comparison
    names = list(results)
    labels = [n.replace(" ", "\n") for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(names))
    axes[0].bar(x - 0.2, [results[n]["rmse"] for n in names], 0.4, label="RMSE")
    axes[0].bar(x + 0.2, [results[n]["mae"] for n in names], 0.4, label="MAE")
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].set_ylabel("Error (stars, lower is better)")
    axes[0].set_title("Held-out rating prediction")
    axes[0].legend()
    axes[1].bar(
        x - 0.2,
        [results[n][f"precision_at_{K}"] for n in names],
        0.4,
        label=f"Precision@{K}",
    )
    axes[1].bar(
        x + 0.2,
        [results[n][f"recall_at_{K}"] for n in names],
        0.4,
        label=f"Recall@{K}",
    )
    axes[1].set_xticks(x, labels, fontsize=8)
    axes[1].set_ylabel("Score (higher is better)")
    axes[1].set_title(f"Top-{K} ranking (relevant = rating >= {RELEVANCE_THRESHOLD})")
    axes[1].legend()
    fig.suptitle("Recommender approaches compared on the same test split",
                 fontweight="bold")
    fig.savefig(FIGURES / "model_comparison.svg")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ratings, movies = load_data()
    train, test = per_user_split(ratings)

    user_ids = sorted(ratings["userId"].unique())
    movie_ids = sorted(ratings["movieId"].unique())
    user_pos = {u: i for i, u in enumerate(user_ids)}
    movie_pos = {m: i for i, m in enumerate(movie_ids)}
    movie_lookup = movies.set_index("movieId")

    matrix = build_train_matrix(train, user_ids, movie_ids)
    observed = matrix > 0
    global_mean = float(train["rating"].mean())
    user_mean = np.where(
        observed.sum(axis=1) > 0,
        matrix.sum(axis=1) / np.maximum(observed.sum(axis=1), 1),
        global_mean,
    ).astype(np.float32)
    centred = np.where(observed, matrix - user_mean[:, None], 0.0).astype(np.float32)

    # --- EDA summary ------------------------------------------------------- #
    per_movie = (
        ratings.groupby("movieId")["rating"]
        .agg(count="count", mean="mean")
        .reset_index()
    )
    per_user = ratings.groupby("userId")["rating"].count()
    timestamps = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
    top10_share = per_movie.nlargest(10, "count")["count"].sum() / len(ratings)
    genre_counts = (
        movies["genres"].str.get_dummies(sep="|").sum().sort_values(ascending=False)
    )
    eda = {
        "ratings": int(len(ratings)),
        "users": int(ratings["userId"].nunique()),
        "movies_rated": int(ratings["movieId"].nunique()),
        "movies_in_catalog": int(len(movies)),
        "movies_in_catalog_with_no_ratings": int(
            len(movies) - ratings["movieId"].nunique()
        ),
        "sparsity_pct": float(
            100 * (1 - len(ratings) / (len(user_ids) * len(movie_ids)))
        ),
        "rating_mean": float(ratings["rating"].mean()),
        "rating_median": float(ratings["rating"].median()),
        "share_ratings_at_least_4": float((ratings["rating"] >= 4).mean()),
        "ratings_per_user_median": float(per_user.median()),
        "ratings_per_user_min": int(per_user.min()),
        "ratings_per_user_max": int(per_user.max()),
        "ratings_per_movie_median": float(per_movie["count"].median()),
        "ratings_per_movie_max": int(per_movie["count"].max()),
        "share_movies_with_at_most_5_ratings": float(
            (per_movie["count"] <= 5).mean()
        ),
        "share_of_all_ratings_from_top10_movies": float(top10_share),
        "rating_date_min": str(timestamps.min().date()),
        "rating_date_max": str(timestamps.max().date()),
        "top_genres": {str(k): int(v) for k, v in genre_counts.head(5).items()},
        "most_rated_movie": str(
            movie_lookup.loc[per_movie.loc[per_movie["count"].idxmax(), "movieId"],
                             "title"]
        ),
    }

    # --- Models ------------------------------------------------------------ #
    pop_pred, pop_rank, pop_cov, train_counts, shrunk_mean = popularity_model(
        matrix, user_mean, global_mean
    )
    models: dict[str, tuple] = {"Popularity baseline": (pop_pred, pop_rank, pop_cov)}
    models["User-based CF"] = user_cf_model(centred, observed, user_mean, pop_pred)
    models["Item-item CF"] = item_cf_model(centred, observed, user_mean, pop_pred)
    svd_pred, svd_rank, svd_cov, svd_explained = svd_model(centred, user_mean)
    models[f"Matrix factorisation (SVD-{SVD_COMPONENTS})"] = (
        svd_pred, svd_rank, svd_cov
    )

    candidate_mask = train_counts >= MIN_TRAIN_RATINGS_FOR_CANDIDATE
    results: dict[str, dict] = {}
    for name, (pred, rank_score, coverage) in models.items():
        results[name] = {
            **rating_metrics(pred, coverage, test, user_pos, movie_pos),
            **ranking_metrics(
                rank_score, observed, candidate_mask, test, user_pos, movie_pos
            ),
        }

    # --- Example recommendations from the best personalised model on P@10
    example_model = max(
        (n for n in results if n != "Popularity baseline"),
        key=lambda n: results[n][f"precision_at_{K}"],
    )
    train_per_user = train.groupby("userId").size()
    # Deterministic sample: a moderately active user near the median activity
    target = train_per_user.median()
    example_user = int((train_per_user - target).abs().sort_index().idxmin())
    user_row = user_pos[example_user]
    _, example_rank, _ = models[example_model]
    scores = example_rank[user_row].copy()
    scores[observed[user_row]] = -np.inf
    scores[~candidate_mask] = -np.inf
    top_idx = np.argpartition(-scores, K)[:K]
    top_idx = top_idx[np.argsort(-scores[top_idx])]

    example_recs = []
    for rank, col in enumerate(top_idx, start=1):
        movie_id = movie_ids[col]
        example_recs.append(
            {
                "rank": rank,
                "movieId": int(movie_id),
                "title": str(movie_lookup.loc[movie_id, "title"]),
                "genres": str(movie_lookup.loc[movie_id, "genres"]),
                "predicted_rating": round(float(np.clip(scores[col], 0.5, 5.0)), 3),
                "train_ratings": int(train_counts[col]),
            }
        )
    favourites = (
        train[(train["userId"] == example_user) & (train["rating"] >= 4.5)]
        .merge(movies, on="movieId")
        .sort_values("rating", ascending=False)
        .head(5)
    )
    example = {
        "model": example_model,
        "userId": example_user,
        "train_ratings_by_user": int(train_per_user[example_user]),
        "highly_rated_in_train": [
            {"title": str(r.title), "rating": float(r.rating)}
            for r in favourites.itertuples()
        ],
        "recommendations": example_recs,
    }

    # --- Save outputs ------------------------------------------------------ #
    save_figures(ratings, movies, per_movie, results)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(example_recs).to_csv(
        RESULTS / "example_recommendations.csv", index=False
    )
    payload = {
        "dataset": "MovieLens ml-latest-small (GroupLens)",
        "split": {
            "method": "per-user random 80/20",
            "random_state": RANDOM_STATE,
            "train_ratings": int(len(train)),
            "test_ratings": int(len(test)),
            "ranking_candidates_min_train_ratings": MIN_TRAIN_RATINGS_FOR_CANDIDATE,
            "ranking_candidate_movies": int(candidate_mask.sum()),
            "relevance_threshold": RELEVANCE_THRESHOLD,
        },
        "eda": eda,
        "svd_explained_variance_ratio_sum": svd_explained,
        "models": results,
        "example": example,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    # --- Print summary ----------------------------------------------------- #
    print(f"Ratings: {eda['ratings']:,} | Users: {eda['users']} | "
          f"Movies rated: {eda['movies_rated']:,} | "
          f"Sparsity: {eda['sparsity_pct']:.2f}%")
    print(f"Train: {len(train):,} | Test: {len(test):,} | "
          f"Ranking candidates (>= {MIN_TRAIN_RATINGS_FOR_CANDIDATE} train "
          f"ratings): {candidate_mask.sum():,}")
    print(f"SVD-{SVD_COMPONENTS} explained variance ratio (sum): "
          f"{svd_explained:.3f}\n")
    header = (f"{'Model':<38} {'RMSE':>6} {'MAE':>6} {'P@10':>7} {'R@10':>7} "
              f"{'NDCG@10':>8} {'Cover%':>7}")
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(f"{name:<38} {m['rmse']:>6.4f} {m['mae']:>6.4f} "
              f"{m[f'precision_at_{K}']:>7.4f} {m[f'recall_at_{K}']:>7.4f} "
              f"{m[f'ndcg_at_{K}']:>8.4f} {m['catalog_coverage_pct']:>7.2f}")
    print(f"\nExample: {example_model} recommendations for user {example_user} "
          f"({example['train_ratings_by_user']} train ratings)")
    for rec in example_recs:
        print(f"  {rec['rank']:>2}. {rec['title']} "
              f"(predicted {rec['predicted_rating']:.2f}, "
              f"{rec['train_ratings']} train ratings)")
    print("\nWrote figures/*.svg, results/metrics.json, "
          "results/example_recommendations.csv")


if __name__ == "__main__":
    main()
