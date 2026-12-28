"""Converts the Yambda flat Parquet files into one time-sorted binary event file."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from encore_py.data.eventfile import (
    DISLIKE, LIKE, LISTEN, RECORD, UNDISLIKE, UNLIKE, write_events,
)

SOURCES = {
    "listens": LISTEN,
    "likes": LIKE,
    "dislikes": DISLIKE,
    "unlikes": UNLIKE,
    "undislikes": UNDISLIKE,
}


def _load(path: Path, code: int) -> pl.DataFrame:
    df = pl.read_parquet(path)
    is_listen = "played_ratio_pct" in df.columns
    ratio = pl.col("played_ratio_pct").fill_null(0).clip(0, 100) if is_listen else pl.lit(0)
    track_len = pl.col("track_length_seconds").fill_null(0).clip(0, 65535) if is_listen else pl.lit(0)
    return df.select(
        pl.col("timestamp").cast(pl.UInt32).alias("ts"),
        pl.col("uid").cast(pl.UInt32),
        pl.col("item_id").cast(pl.UInt32).alias("item"),
        track_len.cast(pl.UInt16).alias("track_len"),
        ratio.cast(pl.UInt8).alias("ratio"),
        pl.col("is_organic").cast(pl.UInt8).alias("organic"),
        pl.lit(code, dtype=pl.UInt8).alias("type"),
    ).with_row_index("row")


def convert(src: Path, out: Path) -> int:
    frames = [_load(src / f"{name}.parquet", code) for name, code in SOURCES.items()
              if (src / f"{name}.parquet").exists()]
    if not frames:
        raise FileNotFoundError(f"no Yambda parquet files in {src}")
    # The sort key is a total order, so the output never depends on thread scheduling.
    df = pl.concat(frames).sort(["ts", "uid", "type", "row"])

    records = np.empty(df.height, RECORD)
    for field in ("ts", "uid", "item", "track_len", "ratio"):
        records[field] = df[field].to_numpy()
    records["flags"] = df["type"].to_numpy() | (df["organic"].to_numpy() << np.uint8(7))

    out.parent.mkdir(parents=True, exist_ok=True)
    write_events(out, records)
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("data/yambda/flat/50m"))
    parser.add_argument("--out", type=Path, default=Path("data/events.bin"))
    args = parser.parse_args()
    count = convert(args.src, args.out)
    print(f"wrote {count:,} events to {args.out}")


if __name__ == "__main__":
    main()
