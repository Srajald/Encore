"""Writes the track-to-artist file the Java feature store loads (format: docs/event-file.md)."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

MAGIC = b"ENCMAP01"
HEADER = np.dtype([("magic", "S8"), ("count", "<u4"), ("reserved", "<u4")])


def convert(src: Path, out: Path) -> int:
    df = pl.read_parquet(src)
    if not {"item_id", "artist_id"} <= set(df.columns):
        raise ValueError(f"expected columns item_id and artist_id in {src}, found {df.columns}")
    if isinstance(df.schema["artist_id"], pl.List):
        df = df.with_columns(pl.col("artist_id").list.first())
    # A track with several artists keeps the first one listed.
    df = df.drop_nulls().unique(subset="item_id", keep="first", maintain_order=True).sort("item_id")

    header = np.zeros(1, HEADER)
    header["magic"], header["count"] = MAGIC, df.height
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        header.tofile(f)
        df["item_id"].to_numpy().astype("<u4").tofile(f)
        df["artist_id"].to_numpy().astype("<u4").tofile(f)
    return df.height


def read_track_artists(path: Path) -> tuple[np.ndarray, np.ndarray]:
    header = np.fromfile(path, HEADER, count=1)[0]
    if header["magic"] != MAGIC:
        raise ValueError(f"{path} is not an Encore track-artist file")
    count = int(header["count"])
    tracks = np.fromfile(path, "<u4", count, offset=HEADER.itemsize)
    artists = np.fromfile(path, "<u4", count, offset=HEADER.itemsize + 4 * count)
    return tracks, artists


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("data/yambda/artist_item_mapping.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/track_artists.bin"))
    args = parser.parse_args()
    count = convert(args.src, args.out)
    print(f"wrote {count:,} tracks to {args.out}")


if __name__ == "__main__":
    main()
