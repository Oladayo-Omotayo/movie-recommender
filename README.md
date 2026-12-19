# Movie Recommender — Collaborative Filtering on MovieLens

**Oladayo Omotayo** · MSc Data Science, University of Aberdeen

## In plain English

**The problem.** A streaming service may offer thousands of films, but each
viewer only wants a short list they will actually enjoy. Suggesting the same
famous titles to everyone is easy; suggesting the right film for each person
— without hiding the rest of the catalogue — is the hard part.

**The data.** 100,836 star ratings (0.5 to 5 stars) from 610 people covering
9,724 films, from the public MovieLens dataset.

**How it works, step by step:**

1. Start with the past ratings: who liked which films, and by how much.
2. Hold back 20% of each person's ratings, so the suggestions can be tested
   against films the system has not seen them rate.
3. Try four different ways of suggesting films: simply recommending the most
   popular titles; finding people with similar taste; finding films that
   similar viewers liked; and spotting hidden patterns across all ratings.
4. Score each approach two ways — how close its predicted star rating is,
   and how good its top-10 list is.
5. Also check how much of the catalogue each approach ever suggests, so a
   system that only pushes famous films cannot look better than it is.

![Workflow](figures/workflow.svg)

**What was found.** The approach that predicted star ratings most accurately
was not the one that produced the best top-10 lists. Basing suggestions on
similar films predicted ratings best, while the hidden-patterns approach
ranked the top 10 best. Simply recommending popular films was surprisingly
competitive on ranking — but it only ever suggested 1.7% of the catalogue,
so viewers would rarely discover anything new.

**What this means for a client.** Choose the system by the job it has to do:
predicting a score and building a good shortlist are different jobs, and the
best tool for one is not automatically best for the other. It is also a
warning to measure more than accuracy — a recommender judged on accuracy
alone can quietly narrow what customers ever see.

---

## Technical detail

Four recommender approaches compared honestly on the same held-out split of
real MovieLens ratings: a popularity baseline, user-based collaborative
filtering (CF), item-item CF, and matrix factorisation (TruncatedSVD).
The headline finding is a useful one: **the model that predicts ratings best
is not the model that ranks best, and a plain popularity baseline is
uncomfortably competitive at ranking.**

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | Catalog coverage |
|---|---:|---:|---:|---:|---:|---:|
| Popularity baseline | 0.967 | 0.751 | 0.113 | 0.095 | 0.150 | 1.7% |
| User-based CF | 0.902 | 0.690 | 0.096 | 0.082 | 0.127 | 5.6% |
| Item-item CF | **0.885** | **0.669** | 0.049 | 0.050 | 0.066 | **26.2%** |
| Matrix factorisation (SVD-50) | 0.925 | 0.716 | **0.116** | **0.109** | **0.162** | 17.7% |

All numbers are from an actual run of [`src/train.py`](src/train.py)
(seed 42) and are saved in [`results/metrics.json`](results/metrics.json).

![Model comparison](figures/model_comparison.svg)

## Data

[MovieLens `ml-latest-small`](https://grouplens.org/datasets/movielens/latest/)
from the GroupLens Research Group, downloaded by
[`src/download_data.py`](src/download_data.py) — **the data are not committed
to this repository** (`data/` is git-ignored).

- **100,836 ratings** (0.5–5.0 stars, half-star steps) from **610 users** on
  **9,724 rated movies** (9,742 in the catalog; 18 have no ratings at all),
  recorded between 29 Mar 1996 and 24 Sep 2018.
- Every user rated at least 20 movies (median 70.5, max 2,698 — one very
  prolific rater). No demographic information is included.
- GroupLens describes this as a *development* dataset that may change over
  time, not a fixed benchmark dataset.

### Licence and attribution

The dataset is used under the GroupLens usage licence: it may be used for
research purposes provided the use is acknowledged, no endorsement by the
University of Minnesota or GroupLens is stated or implied, redistribution is
under the same conditions, and it is not used for commercial or
revenue-bearing purposes without permission. Please cite:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
> History and Context. *ACM Transactions on Interactive Intelligent Systems
> (TiiS)* 5, 4: 19:1–19:19. <https://doi.org/10.1145/2827872>

## Exploratory findings

**Ratings skew positive.** Mean and median are both ≈3.5 stars and 48.2% of
ratings are 4 stars or higher — people mostly rate films they chose to watch
and expected to like, so "relevant" (≥4.0) is a generous label.

![Rating distribution](figures/rating_distribution.svg)

**The matrix is 98.30% sparse, with a long popularity tail.** The median
movie has only 3 ratings and 66.4% of movies have at most 5, while the most
rated movie (*Forrest Gump (1994)*) has 329. The top 10 movies account for
just 2.7% of all ratings, so attention is spread out — but per-movie evidence
is thin for most of the catalog, which is exactly what makes CF hard here.
Popular movies also tend to have higher mean ratings, partly because good
films attract viewers and partly because obscure films' means are noisy.

![Popularity bias](figures/popularity_bias.svg)

Drama (4,361 catalog movies) and Comedy (3,756) dominate the catalog,
followed by Thriller, Action and Romance.

## Methods

**Split.** Per-user random 80/20 split (80,672 train / 20,164 test ratings,
seed 42), so every user appears in training. This is a random, not temporal,
split — see Limitations.

**Models** (all implemented from scratch with NumPy/SciPy/scikit-learn):

1. **Popularity baseline** — predicts each movie's mean rating shrunk towards
   the global mean (prior weight 10 ratings); ranks movies by training rating
   count. No personalisation at all.
2. **User-based CF** — cosine similarity between users on user-centred
   ratings, top-30 neighbours.
3. **Item-item CF** — cosine similarity between movies, top-30 neighbours,
   computed in blocks to bound memory.
4. **Matrix factorisation** — `TruncatedSVD` with 50 components on the
   user-centred rating matrix (missing entries treated as 0, i.e. "average
   for that user"); the 50 components capture 48.3% of the variance of that
   centred, zero-imputed matrix.

Both CF models use **significance weighting** (similarities based on few
co-raters are down-weighted: full weight at ≥50 co-rated movies for users,
≥10 co-raters for movies) and **shrink predictions towards the shrunk movie
mean when neighbour support is weak**. This matters: without it, a single
neighbour can saturate a prediction (in an early run every top-10 score for
the example user tied at exactly 4.50) and ranking degenerates. CF test
coverage (share of test ratings with at least one contributing neighbour,
before fallback) is 90.7% for user-based and 87.8% for item-item CF.

**Evaluation.** RMSE/MAE on all held-out ratings (predictions clipped to
0.5–5.0), plus Precision@10, Recall@10 and NDCG@10 averaged over the 604
users with at least one relevant held-out rating (≥4.0 stars). Ranking
candidates are the 3,223 movies with at least 5 training ratings, excluding
movies the user already rated in training. I also report catalog coverage
(share of candidate movies ever recommended) and the popularity of
recommended movies, because accuracy alone hides popularity bias.

## Results and interpretation

- **Item-item CF predicts ratings best** (RMSE 0.885, 8.5% below the
  popularity baseline), followed by user-based CF (0.902). Neighbourhood
  methods are good at estimating *how much* a known user will like a known
  movie.
- **SVD ranks best** (Precision@10 0.116, Recall@10 0.109, NDCG@10 0.162)
  despite middling RMSE — latent factors generalise better for ordering a
  top-10 list than for pinpointing a star rating.
- **Popularity is a strong ranking baseline** (Precision@10 0.113, almost
  matching SVD) while recommending only 1.7% of the candidate catalog, with
  a median of 189 training ratings per recommended movie. This is partly
  exposure bias in offline evaluation: held-out "relevant" movies are
  disproportionately popular ones the user actually watched, so recommending
  famous films is rewarded whether or not it is personal.
- **Item-item CF explores the catalog most** (26.2% coverage; median 62
  training ratings per recommendation) but scores worst on ranking. Some of
  that gap is real, and some is the evaluation: a niche film the user would
  love but never rated in the test set counts as a miss, so offline
  precision penalises discovery.

## Example recommendations

Sample user 86 (56 training ratings; near the median activity level) rated
*Star Wars: Episode IV – A New Hope (1977)*, *The Shawshank Redemption
(1994)*, *Mission: Impossible (1996)*, *Sliding Doors (1998)* and *The
Matrix (1999)* at 4.5 stars in training. Top-10 from the best-ranking
personalised model (SVD-50), also saved to
[`results/example_recommendations.csv`](results/example_recommendations.csv):

| # | Movie | Genres | Predicted | Train ratings |
|---:|---|---|---:|---:|
| 1 | Pulp Fiction (1994) | Comedy\|Crime\|Drama\|Thriller | 4.07 | 257 |
| 2 | Dead Poets Society (1989) | Drama | 4.04 | 64 |
| 3 | Psycho (1960) | Crime\|Horror | 4.03 | 70 |
| 4 | Clockwork Orange, A (1971) | Crime\|Drama\|Sci-Fi\|Thriller | 4.03 | 101 |
| 5 | Usual Suspects, The (1995) | Crime\|Mystery\|Thriller | 4.02 | 171 |
| 6 | Office Space (1999) | Comedy\|Crime | 4.02 | 70 |
| 7 | Princess Bride, The (1987) | Action\|Adventure\|Comedy\|Fantasy\|Romance | 4.02 | 112 |
| 8 | Crouching Tiger, Hidden Dragon (Wo hu cang long) (2000) | Action\|Drama\|Romance | 4.02 | 90 |
| 9 | Requiem for a Dream (2000) | Drama | 4.02 | 75 |
| 10 | American History X (1998) | Crime\|Drama | 4.02 | 100 |

The list leans towards acclaimed crime/drama, consistent with the user's
favourites — but note the predicted scores are compressed into 4.02–4.07, so
the ordering carries more information than the absolute values, and every
pick is already fairly popular. Personalisation here is real but modest.

## Cold start

This dataset cannot evaluate cold start: every user has ≥20 ratings by
construction, and the ranking candidate filter (≥5 training ratings) excludes
the long tail, including the 18 catalog movies with no ratings. In a real
system I would handle it explicitly:

- **New user** — start from the popularity/shrunk-mean baseline, ask for a
  few seed movies or favourite genres at sign-up (content-based profile from
  genres/tags), and blend in CF as ratings arrive, with some exploration so
  the profile is not trapped by the first clicks.
- **New movie** — no CF signal exists, so use content similarity (genres,
  tags, cast/director if available) to place it near known movies, surface it
  to users who like those neighbours, and reserve a small exploration slot in
  recommendations so it can accumulate ratings.
- **Feedback loops** — popularity-driven recommendations generate more
  ratings for popular movies, reinforcing the bias quantified above;
  coverage/diversity metrics and exploration counteract this.

## Limitations

- Random per-user split, not temporal: the model effectively sees each
  user's future taste and each movie's eventual popularity. A time-based
  split would be a stricter, more realistic test.
- Offline ranking treats unrated as not relevant, which favours popularity
  and penalises discovery (see above). No online/A-B evaluation is possible
  here.
- Hyperparameters (30 neighbours, 50 SVD components, shrinkage weights) were
  fixed a priori, not tuned on a validation split, so model comparisons are
  indicative rather than optimal for any single approach.
- TruncatedSVD treats missing ratings as the user's mean; a properly
  regularised ALS/SGD factorisation trained only on observed ratings would
  likely beat it on RMSE.
- Genres, tags and timestamps are used only for EDA/example output, not as
  model features; there is no implicit-feedback (views/clicks) signal.
- Small, dated development dataset (ratings end in 2018); results will not
  transfer directly to a modern streaming catalog.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py   # optional: train.py downloads automatically
python src/train.py
```

`src/train.py` runs end-to-end: downloads the data if missing, prints the
EDA summary and model table, and writes `figures/*.svg`,
`results/metrics.json` and `results/example_recommendations.csv`.

## Repository structure

```
├── README.md
├── requirements.txt
├── .gitignore                  # data/ is never committed
├── figures/
│   ├── rating_distribution.svg
│   ├── popularity_bias.svg
│   ├── model_comparison.svg
│   └── workflow.svg
├── results/
│   ├── metrics.json            # EDA + metrics + example from the actual run
│   └── example_recommendations.csv
└── src/
    ├── download_data.py        # GroupLens download + licence note
    ├── train.py                # EDA, models, evaluation, figures
    └── make_workflow_diagram.py  # plain-English workflow diagram
```

## Next steps

- Regularised ALS matrix factorisation and implicit-feedback weighting.
- Hybrid content + CF model using genres/tags (also the cold-start path).
- Temporal split, plus diversity/novelty metrics alongside accuracy.
- Validation-based hyperparameter selection instead of fixed settings.
