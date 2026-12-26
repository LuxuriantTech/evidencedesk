#!/usr/bin/env bash
# Launch only disposable loopback services. Never inherit a remote Docker context.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${DOCKER_HOST-}${DOCKER_CONTEXT-}" || "$(docker context inspect --format '{{.Endpoints.docker.Host}}')" != unix://* ]]; then
  echo 'Use a local Unix socket with Docker and unset DOCKER_HOST and DOCKER_CONTEXT.' >&2
  exit 1
fi

pg='' redis=''
cleanup() {
  local id
  for id in "$redis" "$pg"; do
    if [[ -n "$id" ]]; then docker rm -fv "$id" >/dev/null || echo "Check container $id" >&2; fi
  done
}
trap cleanup EXIT
pg=$(docker run -d -p 127.0.0.1::5432 --tmpfs /var/lib/postgresql/data \
  -e POSTGRES_DB=ed_test -e POSTGRES_USER=evidencedesk -e POSTGRES_PASSWORD=evidencedesk-local-only \
  pgvector/pgvector@sha256:ccc6e83d6e35e931dc7c5def2022729d5a6c370318d099181995567ff1fb4d6b)
redis=$(docker run -d -p 127.0.0.1::6379 --tmpfs /data \
  redis@sha256:ff02b58f971e7d7d156a1267e283fcbbeee91773b6aa36c49dac28ecfe28eadf)

for _ in {1..30}; do
  if docker exec "$pg" pg_isready -qh 127.0.0.1 -U evidencedesk -d ed_test &&
     docker exec "$redis" redis-cli ping | grep -q PONG; then break; fi
  sleep 1
done
docker exec "$pg" pg_isready -h 127.0.0.1 -U evidencedesk -d ed_test
docker exec "$redis" redis-cli ping | grep -q PONG
ED_TEST_PG_PORT=$(docker port "$pg" 5432/tcp)
ED_TEST_REDIS_PORT=$(docker port "$redis" 6379/tcp)
export ED_TEST_PG_PORT="${ED_TEST_PG_PORT##*:}" ED_TEST_REDIS_PORT="${ED_TEST_REDIS_PORT##*:}"
DATABASE_URL=$(uv run --frozen python -c 'from scripts.disposable_services import database_url; print(database_url())')
REDIS_URL=$(uv run --frozen python -c 'from scripts.disposable_services import redis_url; print(redis_url())')
export DATABASE_URL REDIS_URL
uv run --frozen alembic upgrade head
uv run --frozen pytest apps/api/tests apps/worker/tests "$@"
