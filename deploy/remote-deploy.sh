#!/usr/bin/env bash
# OPTIONAL, PAID / SELF-HOSTED PATH (the $0 deployment is deploy/aws). Build and (re)start the production stack on a Docker host. Run from anywhere inside the checkout:
#   bash deploy/remote-deploy.sh
# Called by .github/workflows/deploy.yml after it checks out the commit to deploy, and by
# deploy/ec2-bootstrap.sh on first setup.
#
# Env (or .env): USE_GPU=auto|1|0   add docker-compose.gpu.yml (auto = when nvidia-smi sees a GPU)
#                COMPOSE_PROFILES   e.g. "ingest" keeps GROBID + the daily ingest running
set -euo pipefail
cd "$(dirname "$0")/.."

[[ -f .env ]] || { echo "no .env in $PWD - run deploy/ec2-bootstrap.sh first" >&2; exit 1; }

dotenv() { sed -n "s/^$1=//p" .env | tail -n1 | tr -d '\r'; }
use_gpu=${USE_GPU:-$(dotenv USE_GPU)}
use_gpu=${use_gpu:-auto}

files=(-f docker-compose.yml -f deploy/docker-compose.prod.yml)
if [[ $use_gpu == 1 ]] || { [[ $use_gpu == auto ]] && command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; }; then
  files+=(-f docker-compose.gpu.yml)
  echo "GPU: on"
else
  echo "GPU: off (CPU inference)"
fi
dc() { docker compose "${files[@]}" "$@"; }

dc config -q
dc up -d --build
dc ps

# Wait for the API container's own healthcheck (Caddy and the public URL are checked by the workflow).
cid=$(dc ps -q api)
for _ in $(seq 1 90); do
  status=$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$cid" 2>/dev/null || echo missing)
  case $status in
    healthy|running) echo "api: $status"; break ;;
    exited|dead|missing) echo "api: $status" >&2; dc logs --tail 100 api >&2; exit 1 ;;
  esac
  sleep 5
done
[[ $status == healthy || $status == running ]] || { echo "api not healthy after 450 s (last: $status)" >&2; dc logs --tail 100 api >&2; exit 1; }

# Old image layers pile up with every --build.
docker image prune -f >/dev/null
