"""Writes a small dataset in the Yambda flat layout, for tests and CI."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from encore_py.constants import DAY, LAST_TIMESTAMP


def write_synthetic(root: Path, users: int = 300, items: int = 3000, listens: int = 150_000,
                    seed: int = 7, pushed: float = 0.0) -> Path:
    """Listeners belong to taste clusters and mostly play tracks from their own
    cluster, so a personalised model has something to find. Returns the flat/50m folder.

    `pushed` imitates an earlier recommender that promoted hits to everyone: that share
    of the plays not marked organic go to a track drawn by popularity alone, whatever
    the listener's taste. At 0 the organic flag is a coin flip that means nothing."""
    rng = np.random.default_rng(seed)
    clusters = 10
    user_cluster = rng.integers(0, clusters, users)
    item_cluster = rng.integers(0, clusters, items)
    popularity = rng.permutation(1.0 / np.arange(1, items + 1) ** 0.8)

    def timestamps(n: int) -> np.ndarray:
        return (rng.integers((LAST_TIMESTAMP - 30 * DAY) // 5, LAST_TIMESTAMP // 5, n) * 5).astype(np.uint32)

    uid = rng.integers(0, users, listens)
    item = np.empty(listens, np.int64)
    for c in range(clusters):
        weights = popularity * np.where(item_cluster == c, 20.0, 1.0)
        mask = user_cluster[uid] == c
        item[mask] = rng.choice(items, mask.sum(), p=weights / weights.sum())

    out = root / "flat" / "50m"
    out.mkdir(parents=True, exist_ok=True)

    def frame(u, i, extra=None) -> pl.DataFrame:
        data = {
            "uid": u.astype(np.uint32),
            "timestamp": timestamps(len(u)),
            "item_id": i.astype(np.uint32),
            "is_organic": rng.integers(0, 2, len(u)).astype(np.uint8),
        }
        return pl.DataFrame({**data, **(extra or {})}).sort(["uid", "timestamp"])

    played = frame(uid, item, {
        "played_ratio_pct": rng.integers(1, 101, listens).astype(np.uint16),
        "track_length_seconds": rng.integers(60, 400, listens).astype(np.uint32),
    })
    if pushed > 0:
        # A separate generator, so the rest of the dataset is the same with or without this.
        push = np.random.default_rng(seed + 1)
        hits = popularity ** 2 / (popularity ** 2).sum()
        swap = (played["is_organic"].to_numpy() == 0) & (push.random(listens) < pushed)
        tracks = played["item_id"].to_numpy().copy()
        tracks[swap] = push.choice(items, int(swap.sum()), p=hits)
        played = played.with_columns(pl.Series("item_id", tracks.astype(np.uint32)))
    played.write_parquet(out / "listens.parquet")

    for name, n in (("likes", 3000), ("dislikes", 500), ("unlikes", 100), ("undislikes", 50)):
        frame(rng.integers(0, users, n), rng.integers(0, items, n)).write_parquet(out / f"{name}.parquet")

    # Twenty tracks per artist; the mapping sits beside flat/, as in the real dataset.
    track = np.arange(items, dtype=np.uint32)
    pl.DataFrame({"item_id": track, "artist_id": track // 20}).sample(
        fraction=1.0, shuffle=True, seed=seed).write_parquet(root / "artist_item_mapping.parquet")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("build/synthetic/yambda"))
    parser.add_argument("--users", type=int, default=300)
    parser.add_argument("--items", type=int, default=3000)
    parser.add_argument("--listens", type=int, default=150_000)
    parser.add_argument("--pushed", type=float, default=0.0,
                        help="share of non-organic plays that go to popular tracks regardless of taste")
    args = parser.parse_args()
    out = write_synthetic(args.dest, args.users, args.items, args.listens, pushed=args.pushed)
    print(f"wrote a synthetic dataset to {out}")


if __name__ == "__main__":
    main()
