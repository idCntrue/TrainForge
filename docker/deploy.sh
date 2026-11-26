#!/bin/sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$PROJECT_DIR"

NEW_TAG=${1:-"manual-$(date +%Y%m%d%H%M%S)"}
case "$NEW_TAG" in
  *[!A-Za-z0-9._-]*|'') echo "Invalid image tag: $NEW_TAG" >&2; exit 2 ;;
esac

OLD_API_CONTAINER=$(docker compose ps -q api 2>/dev/null || true)
OLD_API_IMAGE=
if [ -n "$OLD_API_CONTAINER" ]; then
  OLD_API_IMAGE=$(docker inspect --format '{{.Config.Image}}' "$OLD_API_CONTAINER" 2>/dev/null || true)
fi
OLD_TAG=${OLD_API_IMAGE##*:}
if [ -z "$OLD_API_IMAGE" ] || [ "$OLD_TAG" = "$OLD_API_IMAGE" ]; then
  OLD_TAG=latest
fi

persist_tag() {
  tag=$1
  if grep -q '^IMAGE_TAG=' .env 2>/dev/null; then
    sed -i "s/^IMAGE_TAG=.*/IMAGE_TAG=$tag/" .env
  else
    printf '\nIMAGE_TAG=%s\n' "$tag" >> .env
  fi
}

rollback() {
  echo "Health check failed; rollback to image tag $OLD_TAG" >&2
  export IMAGE_TAG=$OLD_TAG
  persist_tag "$OLD_TAG"
  docker compose up -d --no-build --remove-orphans
}

cleanup_docker_storage() {
  echo "Cleaning Docker build cache and obsolete TrainForge images"
  docker builder prune -af || true
  docker images --format '{{.Repository}} {{.Tag}}' | while read -r repository tag; do
    case "$repository" in
      yolo-model-factory-api|yolo-model-factory-web)
        if [ "$tag" = "$NEW_TAG" ] || [ "$tag" = "$OLD_TAG" ]; then
          continue
        fi
        docker image rm "$repository:$tag" >/dev/null 2>&1 || true
        ;;
    esac
  done
  docker image prune -f >/dev/null 2>&1 || true
}

test -f .env || { echo "Missing $PROJECT_DIR/.env" >&2; exit 2; }
# Migrate only the former project default; preserve intentional custom limits.
if grep -q '^TRAINING_MIN_FREE_DISK_GB=10$' .env; then
  sed -i 's/^TRAINING_MIN_FREE_DISK_GB=10$/TRAINING_MIN_FREE_DISK_GB=8/' .env
fi
export IMAGE_TAG=$NEW_TAG
# The commit SHA is the only trace of the build inside the image, because the
# deployment tar excludes .git. CI passes it as the tag; update-from-package.sh
# passes the real commit from .git-sha, which a package tag cannot express.
export YOLO_FACTORY_GIT_SHA=${YOLO_FACTORY_GIT_SHA:-$NEW_TAG}
docker compose config --quiet

cleanup_docker_storage
echo "Building Docker images with tag $NEW_TAG"
docker compose build

if docker compose ps --status running --services 2>/dev/null | grep -qx api; then
  backup_name="factory.pre-deploy-$(date +%Y%m%d-%H%M%S).db"
  docker compose exec -T api python3.10 -c \
    "import sqlite3; src=sqlite3.connect('/data/registry/factory.db'); dst=sqlite3.connect('/data/registry/$backup_name'); src.backup(dst); dst.close(); src.close()"
  echo "SQLite backup created: /data/registry/$backup_name"
fi

docker compose up -d --no-build --remove-orphans

WEB_PORT=$(sed -n 's/^WEB_PORT=//p' .env | tail -n 1)
WEB_PORT=${WEB_PORT:-8080}
TLS_ENABLED=$(sed -n 's/^TLS_ENABLED=//p' .env | tail -n 1)
TLS_ENABLED=${TLS_ENABLED:-0}

# With TLS on, port 80 answers every path with a 308 redirect issued by nginx
# itself, so probing it proves nothing about the API behind it: curl --fail
# treats 3xx as success. Probe the TLS listener instead and skip certificate
# verification only because 127.0.0.1 is not in the certificate.
if [ "$TLS_ENABLED" = "1" ]; then
  TLS_PORT=$(sed -n 's/^WEB_TLS_PORT=//p' .env | tail -n 1)
  TLS_PORT=${TLS_PORT:-8443}
  HEALTH_URL="https://127.0.0.1:$TLS_PORT/api/health"
  HEALTH_CURL_OPTS="--fail --silent --show-error --insecure"
else
  HEALTH_URL="http://127.0.0.1:$WEB_PORT/api/health"
  HEALTH_CURL_OPTS="--fail --silent --show-error"
fi

attempt=0
while [ "$attempt" -lt 60 ]; do
  if curl $HEALTH_CURL_OPTS "$HEALTH_URL" >/dev/null; then
    persist_tag "$NEW_TAG"
    cleanup_docker_storage
    echo "Deployment healthy: image tag $NEW_TAG, $HEALTH_URL"
    exit 0
  fi
  attempt=$((attempt + 1))
  sleep 2
done

rollback
exit 1
