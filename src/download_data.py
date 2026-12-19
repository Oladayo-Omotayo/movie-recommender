"""Download the MovieLens ml-latest-small dataset from GroupLens.

The data are NOT committed to this repository. They are downloaded into
``data/`` (git-ignored) under the GroupLens usage licence: research use,
attribution required, no commercial use without permission, and no implied
endorsement by the University of Minnesota or GroupLens.

Citation: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens
Datasets: History and Context. ACM Transactions on Interactive Intelligent
Systems (TiiS) 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ml-latest-small"


def ensure_data() -> Path:
    """Download and extract the dataset if it is not already present."""
    if (DATA_DIR / "ratings.csv").exists() and (DATA_DIR / "movies.csv").exists():
        return DATA_DIR

    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    archive = DATA_DIR.parent / "ml-latest-small.zip"
    print(f"Downloading {URL} ...")
    urllib.request.urlretrieve(URL, archive)  # noqa: S310 - fixed GroupLens URL
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(DATA_DIR.parent)
    archive.unlink()

    for name in ("ratings.csv", "movies.csv"):
        if not (DATA_DIR / name).exists():
            raise FileNotFoundError(f"Expected {name} after extracting {URL}")
    print(f"Dataset ready in {DATA_DIR}")
    return DATA_DIR


if __name__ == "__main__":
    ensure_data()
