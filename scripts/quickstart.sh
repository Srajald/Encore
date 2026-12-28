#!/usr/bin/env bash
# One command from a fresh build to a running service, on generated data.
#
# It trains a small model and ranker, checks the Java replay against Python, and
# then starts the HTTP service on port 8080 with what it trained. The Docker image
# runs this script. Stop the service with Ctrl-C.
set -euo pipefail
cd "$(dirname "$0")/.."
work=build/synthetic-ranker
port=${PORT:-8080}

bash scripts/ranker-synthetic.sh

echo
echo "Starting the service on port $port. From another terminal, try:"
echo "  curl 'localhost:$port/recommendations?listener=1&k=10'"
echo "  curl -X POST localhost:$port/events -H 'Content-Type: application/json' -d '{\"listener\":1,\"track\":42}'"
echo "  curl localhost:$port/health"
echo
exec java --add-modules jdk.incubator.vector -jar java/encore-service/target/encore-service-0.1.0.jar \
    --server.port="$port" --encore.artifacts="$work/holdout" --encore.state="$work/state" \
    --encore.artists="$work/track_artists.bin" --encore.ranker="$work/holdout/ranker.bin"
