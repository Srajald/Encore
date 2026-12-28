#!/usr/bin/env bash
# Measures latency under load on the small generated dataset, with two garbage collectors.
#
#   1. The engine inside the load generator's JVM: history, model, index and ranker, no HTTP.
#   2. The running service over HTTP.
#
# Each is run with G1 and with ZGC, and every run adds a section to
# build/synthetic-ranker/latency.md. The numbers describe this machine and this small
# dataset; the README has the same commands for the real data.
#
# Run scripts/ranker-synthetic.sh first: this uses the model, ranker and events it leaves behind.
set -euo pipefail
cd "$(dirname "$0")/.."
work=build/synthetic-ranker
out="$work/latency.md"
port=8089
[ -f "$work/holdout/ranker.bin" ] || { echo "run scripts/ranker-synthetic.sh first" >&2; exit 1; }

major=$(java -XshowSettings:properties -version 2>&1 | sed -n 's/.*java.specification.version = //p')
zgc="-XX:+UseZGC"
[ "$major" -lt 23 ] && zgc="$zgc -XX:+ZGenerational"   # generational ZGC became the default in JDK 23
load=(--events "$work/events.bin" --rates 200,400,800,1600,3200 --seconds 10 --warmup-seconds 5 --out "$out")
rm -f "$out"

engine() {   # collector flags, section title
    # shellcheck disable=SC2086
    java $1 -Xmx2g --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar \
        dev.encore.bench.LoadTest --mode engine "${load[@]}" --append true --title "$2" \
        --artifacts "$work/holdout" --artists "$work/track_artists.bin" --ranker "$work/holdout/ranker.bin"
}

service() {   # collector flags, section title
    rm -rf "$work/state"
    # shellcheck disable=SC2086
    java $1 -Xmx2g --add-modules jdk.incubator.vector -jar java/encore-service/target/encore-service-0.1.0.jar \
        --server.port=$port --encore.artifacts="$work/holdout" --encore.state="$work/state" \
        --encore.artists="$work/track_artists.bin" --encore.ranker="$work/holdout/ranker.bin" \
        > "$work/service.log" 2>&1 &
    local pid=$!
    trap 'kill $pid 2>/dev/null || true' EXIT
    for _ in $(seq 1 120); do
        curl -sf "localhost:$port/health" > /dev/null && break
        kill -0 $pid 2>/dev/null || { echo "the service stopped; see $work/service.log" >&2; exit 1; }
        sleep 1
    done
    java --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar \
        dev.encore.bench.LoadTest --mode http --url "http://localhost:$port" "${load[@]}" --append true --title "$2"
    kill $pid
    wait $pid 2>/dev/null || true
    trap - EXIT
}

engine "-XX:+UseG1GC" "Engine in process, G1"
engine "$zgc" "Engine in process, ZGC"
service "-XX:+UseG1GC" "Service over HTTP, G1"
service "$zgc" "Service over HTTP, ZGC"
echo "wrote $out"
