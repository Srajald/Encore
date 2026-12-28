#!/usr/bin/env bash
# Builds the demo page's data from generated data: no download and no GPU needed.
#
# It runs the ranker and bias scripts, benchmarks the index, puts the engine under a
# short load, records a replay for a few listeners, and gathers the figures into
# one file the page reads. Give a path to write it somewhere other than demo/data.js:
#
#   bash scripts/demo-synthetic.sh build/demo-check/data.js
#
# Then open demo/index.html. Needs the Python package installed
# (pip install -e "python[dev,train,rank,bench]") and the Java build done (mvn -f java/pom.xml verify).
set -euo pipefail
cd "$(dirname "$0")/.."
work=build/synthetic-ranker
out=${1:-demo/data.js}
run_java() { java --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar "$@"; }

rm -rf build/demo
bash scripts/ranker-synthetic.sh     # the model, the ranker, and build/demo/ranker.json
bash scripts/bias-synthetic.sh       # build/demo/bias.json

run_java dev.encore.bench.IndexReport --vectors "$work/holdout/track_vectors.bin" \
    --queries "$work/holdout/sample_tastes.bin" --out "$work/index-benchmark.md" --json build/demo/index.json
if python -c "import hnswlib" 2>/dev/null; then
    python -m encore_py.index_reference --vectors "$work/holdout/track_vectors.bin" \
        --queries "$work/holdout/sample_tastes.bin" --json build/demo/hnswlib.json
else
    echo "hnswlib is not installed (pip install -e \"python[bench]\"); the page will show the Java index alone"
fi

run_java dev.encore.bench.LoadTest --mode engine --events "$work/events.bin" --artifacts "$work/holdout" \
    --artists "$work/track_artists.bin" --ranker "$work/holdout/ranker.bin" \
    --rates 200,400,800,1600 --seconds 8 --warmup-seconds 4 --title "Engine in process" \
    --out "$work/latency-demo.md" --json build/demo/latency.json

run_java dev.encore.bench.DemoTrace --events "$work/events.bin" --artifacts "$work/holdout" \
    --artists "$work/track_artists.bin" --ranker "$work/holdout/ranker.bin" --exact true \
    --json build/demo/trace.json

python -m encore_py.demo --dir build/demo --out "$out" \
    --dataset "generated data that imitates the dataset's layout, not real listeners"
