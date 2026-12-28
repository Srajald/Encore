#!/usr/bin/env bash
# Runs the bias study on a small generated dataset: no download and no GPU needed.
#
# The dataset imitates an earlier recommender that pushed hit tracks: most plays not
# marked organic go to popular tracks whatever the listener's taste. The script fits
# every model twice, on all plays and on organic plays only, and scores each against
# all plays, organic plays and recommendation-driven plays.
#
# Needs the Python package installed (pip install -e "python[dev,train]").
set -euo pipefail
cd "$(dirname "$0")/.."
work=build/synthetic-bias
small=(--steps 300 --dim 32 --length 50 --layers 1 --batch 64 --negatives 256 --device cpu)

python -m encore_py.data.synthetic --dest "$work/yambda" --users 1000 --items 10000 --listens 600000 --pushed 0.8
python -m encore_py.data.convert --src "$work/yambda/flat/50m" --out "$work/events.bin"

python -m encore_py.retrieval.train --events "$work/events.bin" --final \
    --out "$work/retrieval.pt" "${small[@]}"
python -m encore_py.retrieval.train --events "$work/events.bin" --final --organic-only \
    --out "$work/retrieval-organic.pt" "${small[@]}"

python -m encore_py.eval.bias --events "$work/events.bin" --knn-hours 0.5 \
    --model-all "$work/retrieval.pt" --model-organic "$work/retrieval-organic.pt" --out "$work/bias.md" \
    --json build/demo/bias.json
