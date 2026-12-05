#!/usr/bin/env bash
# Build the Docker image and test a running container from outside, as a user would.
#
#   scripts/check_docker.sh        the real models (models/serving, models/pretrained), mounted read-only
#   scripts/check_docker.sh ci     a stand-in model made with the image itself (what CI runs)
#
# Checks, in order: no data/ or models/ inside the image; the app runs as a user without admin
# rights; the container reports "healthy"; the Postman collection (postman/) passes against it.
# Needs Docker and Node.js (for npx). The container is removed at the end, also when a check fails.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-local}"
IMAGE="${IMAGE:-visual-inspection:0.1.0}"
NAME=visual-inspection-check
PORT="${PORT:-8001}"   # not 8000, so it does not clash with a running API or `docker compose up`
NEWMAN_VERSION=6.2.3   # the same as scripts/run_postman_tests.sh
MODELS=""

# Docker Desktop on a Mac keeps docker, and the helper it needs to download images, in ~/.docker/bin.
if ! command -v docker >/dev/null && [ -x "$HOME/.docker/bin/docker" ]; then
  export PATH="$HOME/.docker/bin:$PATH"
fi

cleanup() {
  docker rm --force "$NAME" >/dev/null 2>&1 || true
  if [ -n "$MODELS" ]; then rm -rf "$MODELS"; fi
}
trap cleanup EXIT

case "$MODE" in
  ci|local) ;;
  *) echo "usage: $0 [local|ci]" >&2; exit 2 ;;
esac

echo "--- build the image"
docker build --tag "$IMAGE" .
docker image inspect --format '{{.Size}}' "$IMAGE" | awk '{printf "image size: %.0f MB\n", $1 / 1e6}'

echo "--- check the image"
if ! docker run --rm "$IMAGE" sh -c 'test ! -e /app/data && test ! -e /app/models'; then
  echo "the image contains data/ or models/" >&2
  exit 1
fi
USER_ID="$(docker run --rm "$IMAGE" id -u)"
if [ "$USER_ID" = 0 ]; then
  echo "the app runs as root" >&2
  exit 1
fi
echo "no data/ or models/ inside; runs as user id $USER_ID (not root)"

if [ "$MODE" = ci ]; then
  # The stand-in model is written by a container that runs with our own user id, so the files
  # belong to us; 755 lets the app's user in the next container read them.
  MODELS="$(mktemp -d)"
  chmod 755 "$MODELS"
  docker run --rm --user "$(id -u):$(id -g)" --volume "$MODELS:/out" "$IMAGE" \
    python -m inspection.stand_in /out widget
  MOUNTS=(--volume "$MODELS:/app/models/serving:ro" --env INSPECTION_RANDOM_WEIGHTS=1)
  ENVIRONMENT=postman/ci.postman_environment.json
else
  for folder in models/serving models/pretrained; do
    [ -d "$folder" ] || { echo "$folder is missing (see scripts/export_serving_models.py)" >&2; exit 1; }
  done
  MOUNTS=(--volume "$PWD/models/serving:/app/models/serving:ro"
          --volume "$PWD/models/pretrained:/app/models/pretrained:ro")
  ENVIRONMENT=postman/local.postman_environment.json
fi

echo "--- start a container and wait until it is healthy"
docker rm --force "$NAME" >/dev/null 2>&1 || true
docker run --detach --name "$NAME" --publish "127.0.0.1:$PORT:8000" "${MOUNTS[@]}" "$IMAGE" >/dev/null
STATUS=starting
for _ in $(seq 1 90); do
  STATUS="$(docker inspect --format '{{.State.Health.Status}}' "$NAME")"
  if [ "$STATUS" = healthy ] || [ "$(docker inspect --format '{{.State.Running}}' "$NAME")" != true ]; then
    break
  fi
  sleep 2
done
if [ "$STATUS" != healthy ]; then
  docker logs "$NAME" >&2
  echo "the container did not become healthy (status: $STATUS)" >&2
  exit 1
fi
echo "healthy"

echo "--- run the Postman collection against the container"
npx --yes "newman@$NEWMAN_VERSION" run postman/inspection.postman_collection.json \
  --environment "$ENVIRONMENT" --env-var "baseUrl=http://127.0.0.1:$PORT" --working-dir .
