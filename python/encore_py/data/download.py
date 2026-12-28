"""Downloads the Yambda-50M event files and the artist and album mappings."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

FILES = [f"flat/50m/{name}.parquet" for name in ("listens", "likes", "dislikes", "unlikes", "undislikes")]
FILES += ["artist_item_mapping.parquet", "album_item_mapping.parquet"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/yambda"))
    args = parser.parse_args()
    snapshot_download("yandex/yambda", repo_type="dataset", allow_patterns=FILES, local_dir=args.dest)
    print(f"downloaded to {args.dest}")


if __name__ == "__main__":
    main()
