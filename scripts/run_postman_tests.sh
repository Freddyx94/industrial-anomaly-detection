#!/usr/bin/env bash
# Run the Postman collection (postman/) with Newman against a freshly started API.
#
#   scripts/run_postman_tests.sh        the real models (after scripts/export_serving_models.py)
#   scripts/run_postman_tests.sh ci     a stand-in model: no dataset, no download (what CI runs)
#
# Needs Node.js (for npx). Newman itself is fetched by npx on first use, at the pinned version.
# Steps: start the API in the background, wait until /health answers, run every request and its
# tests, and stop the API again, also when a test fails.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-local}"
PYTHON="${PYTHON:-.venv/bin/python}"
PORT="${PORT:-8000}"
NEWMAN_VERSION=6.2.3

case "$MODE" in
  ci)
    MODELS="$(mktemp -d)"
    "$PYTHON" -m inspection.stand_in "$MODELS" widget
    export INSPECTION_SERVING_DIR="$MODELS" INSPECTION_RANDOM_WEIGHTS=1
    ENVIRONMENT=postman/ci.postman_environment.json
    ;;
  local)
    ENVIRONMENT=postman/local.postman_environment.json
    ;;
  *)
    echo "usage: $0 [local|ci]" >&2
    exit 2
    ;;
esac

"$PYTHON" -m uvicorn api.main:app --port "$PORT" --log-level warning &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT

# Startup loads the models and warms them up; /health answers once that is done.
if ! curl --silent --fail --retry 90 --retry-connrefused --retry-delay 1 --output /dev/null \
     "http://127.0.0.1:$PORT/health"; then
  echo "the API did not become healthy (are the model files there?)" >&2
  exit 1
fi

npx --yes "newman@$NEWMAN_VERSION" run postman/inspection.postman_collection.json \
  --environment "$ENVIRONMENT" --env-var "baseUrl=http://127.0.0.1:$PORT" --working-dir .
