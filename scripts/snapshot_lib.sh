# Shared helpers for snapshot_create.sh and snapshot_restore.sh. Sourced, not executed.
# shellcheck shell=bash
#
# How the scripts reach the databases (no host ports needed, so it works on the prod box too):
#   Postgres  `docker exec` into the running compose `postgres` container (PG_CONTAINER overrides),
#             or a local pg_dump/psql/pg_restore when no container is found (must be >= server 16).
#   Qdrant    HTTP to QDRANT_URL when it answers; otherwise a throwaway curl container that shares the
#             network namespace of the compose `qdrant` container (QDRANT_CONTAINER overrides).
#
# Settings come from the environment, then .env, then defaults:
#   POSTGRES_DSN, QDRANT_URL, QDRANT_COLLECTION, QDRANT_API_KEY, DENSE_MODEL, SPARSE_MODEL

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT" || exit 1

CURL_IMAGE=${CURL_IMAGE:-curlimages/curl:8.11.1}
# shellcheck disable=SC2034  # used by the scripts that source this file
DEFAULT_ASSET=paperqa-snapshot.tar.gz

log() { printf '[snapshot] %s\n' "$*" >&2; }
warn() { printf '[snapshot] WARNING: %s\n' "$*" >&2; }
die() { printf '[snapshot] ERROR: %s\n' "$*" >&2; exit 1; }

# Git Bash on Windows rewrites arguments that look like /paths; docker never needs that.
docker() { MSYS_NO_PATHCONV=1 command docker "$@"; }

# setting KEY DEFAULT -> value from the environment, else the last KEY= line of .env, else DEFAULT.
setting() {
  local key=$1 default=${2:-} val
  val=$(printenv "$key" || true)
  if [[ -z $val && -f .env ]]; then
    val=$(sed -n "s/^${key}=//p" .env | tail -n1)
    val=${val%$'\r'}
  fi
  printf '%s' "${val:-$default}"
}

# Container id of a running service of this compose project ("" when none).
compose_cid() { docker compose ps -q "$1" 2>/dev/null | head -n1 | tr -d '\r'; }

POSTGRES_DSN=$(setting POSTGRES_DSN postgresql://paperqa:paperqa@localhost:5432/paperqa)
QDRANT_URL=$(setting QDRANT_URL http://localhost:6333)
QDRANT_URL=${QDRANT_URL%/}
COLLECTION=$(setting QDRANT_COLLECTION chunks)
QDRANT_API_KEY=$(setting QDRANT_API_KEY "")

# ---------- Postgres ----------
resolve_pg() {
  PG_CONTAINER=${PG_CONTAINER:-$(compose_cid postgres)}
  if [[ -n $PG_CONTAINER ]]; then
    log "postgres: docker exec into container ${PG_CONTAINER:0:12} (DSN as seen from inside it: ${POSTGRES_DSN%%@*}@...)"
  elif command -v pg_dump >/dev/null 2>&1; then
    log "postgres: local client tools against $POSTGRES_DSN"
  else
    die "no running compose 'postgres' container and no local pg_dump. Set PG_CONTAINER=<container name or id>."
  fi
}

# pg TOOL ARGS... -> run pg_dump / pg_restore / psql; stdin and stdout pass through.
pg() {
  local tool=$1; shift
  if [[ -n ${PG_CONTAINER:-} ]]; then docker exec -i "$PG_CONTAINER" "$tool" "$@"; else "$tool" "$@"; fi
}

psql_val() { pg psql "$POSTGRES_DSN" -X -tA -v ON_ERROR_STOP=1 -c "$1" | tr -d '\r'; }

wait_pg() {
  for _ in $(seq 1 60); do
    psql_val "SELECT 1" >/dev/null 2>&1 && return 0
    sleep 2
  done
  die "postgres not reachable after 120 s"
}

# ---------- Qdrant ----------
resolve_qdrant() {
  if [[ -n ${QDRANT_CONTAINER:-} ]]; then
    QMODE=container
  elif curl -fsS -m 5 "$QDRANT_URL/" >/dev/null 2>&1; then
    QMODE=direct
  else
    QDRANT_CONTAINER=$(compose_cid qdrant)
    [[ -n $QDRANT_CONTAINER ]] || die "Qdrant not reachable at $QDRANT_URL and no running compose 'qdrant' container. Set QDRANT_URL or QDRANT_CONTAINER."
    QMODE=container
  fi
  if [[ $QMODE == direct ]]; then
    log "qdrant: $QDRANT_URL"
  else
    log "qdrant: via $CURL_IMAGE in the network namespace of container ${QDRANT_CONTAINER:0:12}"
  fi
}

# qapi METHOD PATH [curl args...] -> response body on stdout. Request bodies come from stdin when
# the curl args say so (-F name=@- / --data-binary @-), so no file paths cross into containers.
qapi() {
  local method=$1 path=$2; shift 2
  local auth=()
  [[ -n $QDRANT_API_KEY ]] && auth=(-H "api-key: $QDRANT_API_KEY")
  if [[ $QMODE == direct ]]; then
    curl -fsS -X "$method" "${auth[@]}" "$@" "$QDRANT_URL$path"
  else
    docker run --rm -i --network "container:$QDRANT_CONTAINER" "$CURL_IMAGE" \
      -fsS -X "$method" "${auth[@]}" "$@" "http://localhost:6333$path"
  fi
}

wait_qdrant() {
  for _ in $(seq 1 60); do
    qapi GET / >/dev/null 2>&1 && return 0
    sleep 2
  done
  die "Qdrant not reachable after 120 s"
}

qdrant_count() {
  qapi POST "/collections/$COLLECTION/points/count" -H 'Content-Type: application/json' -d '{"exact":true}' |
    sed -n 's/.*"count":\([0-9]*\).*/\1/p'
}

qdrant_exists() {
  qapi GET "/collections/$COLLECTION/exists" | grep -q '"exists":true'
}

# manifest_get FILE KEY -> value of KEY=... in a manifest.env file
manifest_get() { sed -n "s/^$2=//p" "$1" | tail -n1 | tr -d '\r'; }
