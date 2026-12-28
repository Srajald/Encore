#!/usr/bin/env bash
# Runs the whole pipeline on a small generated dataset: no download and no GPU needed.
# It trains a tiny model, exports it, and replays the events through the Java engine,
# which fails if its metrics drift from Python's or if two replays differ.
#
# Needs the Python package installed (pip install -e "python[dev,train]") and the
# Java build done (mvn -f java/pom.xml verify).
set -euo pipefail
cd "$(dirname "$0")/.."
work=build/synthetic

python -m encore_py.data.synthetic --dest "$work/yambda"
python -m encore_py.data.convert --src "$work/yambda/flat/50m" --out "$work/events.bin"
python -m encore_py.data.artists --src "$work/yambda/artist_item_mapping.parquet" --out "$work/track_artists.bin"
python -m encore_py.retrieval.train --events "$work/events.bin" --final --out "$work/artifacts/retrieval.pt" \
    --steps 300 --dim 32 --length 50 --layers 1 --batch 64 --negatives 256 --device cpu
python -m encore_py.retrieval.export --checkpoint "$work/artifacts/retrieval.pt" --out "$work/artifacts" \
    --events "$work/events.bin"

java --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar \
    dev.encore.bench.ReplayReport --events "$work/events.bin" --artifacts "$work/artifacts" \
    --artists "$work/track_artists.bin" --out "$work/replay-results.md"
