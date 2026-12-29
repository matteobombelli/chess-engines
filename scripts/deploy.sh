#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
LIVE_URL="${CHESSENGINES_LIVE_URL:-https://apps.matteob.dev/projects/chessengines/}"

for command in docker curl; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "Required command not found: $command" >&2
        exit 1
    fi
done

cd "$REPO_ROOT"

for engine in alphamini minigpt; do
    for file in model.onnx manifest.json; do
        if [[ ! -r "artifacts/$engine/current/$file" ]]; then
            echo "Missing model file: $REPO_ROOT/artifacts/$engine/current/$file" >&2
            echo "Provision a manifest-validated checkpoint, then atomically switch artifacts/$engine/current." >&2
            exit 1
        fi
    done
done

if [[ -n "$(git status --porcelain)" ]]; then
    echo "Refusing to deploy a dirty working tree. Commit or stash changes first." >&2
    exit 1
fi

echo "Testing workspace..."
docker build --target test .

echo "Building images..."
docker compose build

echo "Verifying models and manifests..."
docker compose run --rm --no-deps alphamini alphamini --verify-only
docker compose run --rm --no-deps minigpt minigpt --verify-only

echo "Starting containers..."
docker compose up -d --wait

echo "Verifying live page and API..."
curl --fail --silent --show-error "$LIVE_URL" >/dev/null
for route in random minimax minimax/depth-3 alphamini minigpt; do
    curl --fail --silent --show-error --max-time 60 \
        -H "content-type: application/json" \
        --data '{"san":"1. e4 e5 2. Nf3"}' \
        "${LIVE_URL%/}/api/$route/move" >/dev/null
done

echo "Deployment complete: $LIVE_URL"
