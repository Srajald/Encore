"""Writes the two files TreeRankerTest (Java) reads: a small ranker trained by LightGBM, and the
scores LightGBM itself gives 64 rows. Run it again only if the ranker file format changes:

    python python/tests/make_ranker_sample.py java/encore-core/src/test/resources
"""

import sys
from pathlib import Path

import lightgbm
import numpy as np

from encore_py.ranker.treefile import trees_of, write_ranker

NAMES = ["retrieval_score", "retrieval_rank", "track_plays", "artist_share", "track_popularity_24h"]


def main(out: Path) -> None:
    rng = np.random.default_rng(11)
    groups, size = 60, 25
    features = rng.normal(size=(groups * size, len(NAMES))).astype(np.float32)
    features[:, 1] = np.tile(np.arange(size), groups)
    features[:, 2] = rng.integers(0, 40, groups * size)
    labels = (features[:, 0] + 0.05 * features[:, 2] + rng.normal(size=len(features)) > 2.0).astype(int)
    params = {"objective": "lambdarank", "num_leaves": 7, "min_data_in_leaf": 5, "learning_rate": 0.2,
              "use_missing": False, "seed": 0, "deterministic": True, "force_row_wise": True, "verbose": -1}
    booster = lightgbm.train(params, lightgbm.Dataset(features, labels, group=[size] * groups), 12)

    write_ranker(out / "ranker-sample.bin", NAMES, trees_of(booster))
    rows = features[:64]
    with open(out / "ranker-expected.txt", "w") as f:
        for row, value in zip(rows, booster.predict(rows)):
            f.write(" ".join(f"{x:.9g}" for x in row) + f" {value:.17g}\n")
    print(f"wrote {out / 'ranker-sample.bin'} ({booster.num_trees()} trees) and {out / 'ranker-expected.txt'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
