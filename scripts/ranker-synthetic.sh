#!/usr/bin/env bash
# Runs the second stage end to end on a small generated dataset: no download and no GPU needed.
#
#   1. Python trains a retrieval model that has not seen the last three days before the test gap.
#   2. Java replays those three days through the engine and logs every candidate with its features.
#   3. Python checks a sample of the logged features against the event file, then trains the ranker.
#   4. Java replays the test day with and without the ranker and writes the comparison.
#
# Steps 2 and 4 fail if two runs differ or if the Java scorer disagrees with LightGBM.
#
# Needs the Python package installed (pip install -e "python[dev,train,rank]") and the
# Java build done (mvn -f java/pom.xml verify).
set -euo pipefail
cd "$(dirname "$0")/.."
work=build/synthetic-ranker
days=3
run_java() { java --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar "$@"; }

python -m encore_py.data.synthetic --dest "$work/yambda" --users 1000 --items 10000 --listens 600000
python -m encore_py.data.convert --src "$work/yambda/flat/50m" --out "$work/events.bin"
python -m encore_py.data.artists --src "$work/yambda/artist_item_mapping.parquet" --out "$work/track_artists.bin"

python -m encore_py.retrieval.train --events "$work/events.bin" --holdout-days "$days" \
    --out "$work/holdout/retrieval.pt" \
    --steps 300 --dim 32 --length 50 --layers 1 --batch 64 --negatives 256 --device cpu
python -m encore_py.retrieval.export --checkpoint "$work/holdout/retrieval.pt" --out "$work/holdout" \
    --events "$work/events.bin"

run_java dev.encore.bench.LogFeatures --events "$work/events.bin" --artifacts "$work/holdout" \
    --artists "$work/track_artists.bin" --days "$days" --exact true --check true --out "$work/features.bin"

python -m encore_py.ranker.audit --log "$work/features.bin" --events "$work/events.bin" \
    --artists "$work/track_artists.bin"
python -m encore_py.ranker.train --log "$work/features.bin" --events "$work/events.bin" \
    --out "$work/holdout/ranker.bin" --report "$work/ranker.md"

run_java dev.encore.bench.RankerReport --events "$work/events.bin" --artifacts "$work/holdout" \
    --ranker "$work/holdout/ranker.bin" --log "$work/features.bin" --artists "$work/track_artists.bin" \
    --exact true --out "$work/ranker-results.md" --json build/demo/ranker.json
