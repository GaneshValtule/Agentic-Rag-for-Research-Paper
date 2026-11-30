#!/usr/bin/env bash
# OPTIONAL, PAID / SELF-HOSTED PATH. The $0 deployment is serverless (deploy/aws, docs/deploy.md).
# Needs >= 4 GB RAM: the API alone peaked at ~2.1 GB in tests, so t3.micro/t3.small are too small.
#
# Set up an Ubuntu 24.04 EC2 instance for paperqa: Docker, optional NVIDIA GPU support, swap,
# the checkout, .env, the production stack, the models, and the corpus.
#
#   curl -fsSL https://raw.githubusercontent.com/<owner>/<repo>/main/deploy/ec2-bootstrap.sh -o bootstrap.sh
#   sudo REPO_URL=https://github.com/<owner>/<repo>.git DOMAIN=paperqa.example.com bash bootstrap.sh
#
# Idempotent: every step checks before it acts, so re-running is safe (and needed once after the
# reboot a freshly installed NVIDIA driver asks for). An existing .env is only changed for the
# settings you pass explicitly.
#
# Settings (environment variables; prompted for when run interactively and unset):
#   REPO_URL           git URL to clone (first run). Private repo: SSH URL + a read-only deploy key for APP_USER.
#   BRANCH             default: main
#   APP_DIR            default: /opt/paperqa      (deploy.yml uses the same default, vars.EC2_APP_DIR overrides)
#   APP_USER           owner of the checkout; default: $SUDO_USER, else ubuntu
#   DOMAIN             hostname with a DNS A record pointing here -> automatic HTTPS. Empty: plain HTTP on :80
#   ARXIV_QUERY        corpus query (default: the one in .env.example)
#   OLLAMA_URL_DOCKER  your Ollama server URL; empty = run Ollama on this box (profile local-llm)
#   SMALL_MODEL / STRONG_MODEL   default: qwen2.5:3b / qwen2.5:7b with a GPU, qwen2.5:3b for both on CPU
#   COMPUTE_COST_PER_HOUR        instance price in USD/h, for cost per question (default 0)
#   DAILY_INGEST       container: GROBID + ingest-daily always running (COMPOSE_PROFILES=ingest)
#                      cron:      nightly host cron starts GROBID, ingests new papers, stops GROBID
#                      off:       nothing scheduled
#                      default: container with >= 15 GB RAM, else cron
#   ADMIN_PASSWORD     turns on basic auth (user ADMIN_USER, default admin) for /dashboard/data,
#                      /trace, /feedback/export and the API docs; only the bcrypt hash is stored in
#                      .env. Without it those pages answer 404 (ADMIN_AUTH=off; never public).
#   INSTALL_GPU        auto | 1 | 0   (auto: when an NVIDIA PCI device is present)
#   SWAP_GB            swap file size when there is no swap and < 32 GB RAM (default 8, 0 = none)
#   SNAPSHOT_SOURCE    restore this corpus snapshot instead of ingesting: gh-release:<tag> | s3://... | https://...
#   GH_REPO            owner/repo, needed for gh-release snapshots (public repo; no gh CLI on the box)
set -euo pipefail

if [[ $EUID -ne 0 ]]; then exec sudo -E bash "$0" "$@"; fi
# shellcheck source=/dev/null
. /etc/os-release
[[ ${ID:-} == ubuntu ]] || echo "WARNING: written for Ubuntu 24.04, this is ${PRETTY_NAME:-unknown}" >&2
export DEBIAN_FRONTEND=noninteractive

BRANCH=${BRANCH:-main}
APP_DIR=${APP_DIR:-/opt/paperqa}
APP_USER=${APP_USER:-${SUDO_USER:-ubuntu}}
[[ $APP_USER != root ]] || APP_USER=ubuntu
INSTALL_GPU=${INSTALL_GPU:-auto}
SWAP_GB=${SWAP_GB:-8}
interactive=0; [[ -t 0 ]] && interactive=1

step() { printf '\n==> %s\n' "$*"; }
# ask VAR "question" DEFAULT: keep $VAR if set (even empty), else prompt (interactive) or use DEFAULT.
ask() {
  local var=$1 q=$2 def=${3:-} ans
  if [[ -n ${!var+x} ]]; then return; fi
  if ((interactive)); then
    read -r -p "$q [${def}]: " ans
    printf -v "$var" '%s' "${ans:-$def}"
  else
    printf -v "$var" '%s' "$def"
  fi
}
as_user() { sudo -u "$APP_USER" -H "$@"; }

ram_gb=$(awk '/MemTotal/ {printf "%d", $2/1024/1024 + 0.5}' /proc/meminfo)

# ---------------------------------------------------------------- packages + Docker
step "base packages"
apt-get update -qq
apt-get install -y -qq ca-certificates curl git gnupg openssl pciutils >/dev/null

step "Docker Engine + compose plugin"
if ! docker compose version >/dev/null 2>&1; then
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${UBUNTU_CODENAME:-$VERSION_CODENAME} stable" \
    >/etc/apt/sources.list.d/docker.list
  apt-get update -qq
  apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin >/dev/null
fi
systemctl enable --now docker >/dev/null
id -nG "$APP_USER" | grep -qw docker || usermod -aG docker "$APP_USER"
docker compose version

# ---------------------------------------------------------------- NVIDIA (optional)
has_gpu=0
if [[ $INSTALL_GPU == 1 ]] || { [[ $INSTALL_GPU == auto ]] && lspci | grep -qi nvidia; }; then
  step "NVIDIA driver + container toolkit"
  reboot_needed=0
  if ! nvidia-smi -L >/dev/null 2>&1; then
    apt-get install -y -qq ubuntu-drivers-common >/dev/null
    ubuntu-drivers install --gpgpu
    ver=$(dpkg-query -W -f='${Package}\n' 'nvidia-driver-*-server' 2>/dev/null | grep -oE '[0-9]+' | sort -n | tail -n1 || true)
    [[ -n $ver ]] && apt-get install -y -qq "nvidia-utils-${ver}-server" >/dev/null
    reboot_needed=1
  fi
  if ! dpkg -s nvidia-container-toolkit >/dev/null 2>&1; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
      gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        >/etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update -qq
    apt-get install -y -qq nvidia-container-toolkit >/dev/null
  fi
  if ! docker info 2>/dev/null | grep -qi 'Runtimes:.*nvidia'; then
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker
  fi
  if ((reboot_needed)); then
    echo
    echo "NVIDIA driver installed. Reboot (sudo reboot), then run this script again with the same settings."
    exit 0
  fi
  nvidia-smi -L
  has_gpu=1
fi

# ---------------------------------------------------------------- swap
step "swap"
if [[ -z $(swapon --show --noheadings) ]] && ((ram_gb < 32 && SWAP_GB > 0)); then
  if [[ ! -f /swapfile ]]; then
    fallocate -l "${SWAP_GB}G" /swapfile
    chmod 600 /swapfile
    mkswap /swapfile >/dev/null
  fi
  swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >>/etc/fstab
  sysctl -q vm.swappiness=10
  echo 'vm.swappiness=10' >/etc/sysctl.d/99-paperqa-swap.conf
fi
swapon --show || true

# ---------------------------------------------------------------- checkout
step "checkout in $APP_DIR"
install -d -o "$APP_USER" -g "$APP_USER" "$APP_DIR"
if [[ -d $APP_DIR/.git ]]; then
  as_user git -C "$APP_DIR" fetch --prune origin
  as_user git -C "$APP_DIR" checkout -q "$BRANCH"
  as_user git -C "$APP_DIR" pull --ff-only -q origin "$BRANCH"
else
  ask REPO_URL "Git URL of the repository" ""
  [[ -n $REPO_URL ]] || { echo "REPO_URL is required on the first run" >&2; exit 1; }
  as_user git clone -q --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi
cd "$APP_DIR"
git config --global --add safe.directory "$APP_DIR" 2>/dev/null || true

# ---------------------------------------------------------------- .env
step ".env"
# set_env KEY VALUE: replace KEY=... (or a commented "# KEY=") or append. Values are written verbatim.
set_env() {
  KEY=$1 VAL=$2 awk '
    BEGIN { k = ENVIRON["KEY"]; v = ENVIRON["VAL"]; done = 0 }
    $0 ~ "^#? *" k "=" && !done { print k "=" v; done = 1; next }
    { print }
    END { if (!done) print k "=" v }
  ' .env >.env.tmp && mv .env.tmp .env
}
new_env=0
if [[ ! -f .env ]]; then
  cp .env.example .env
  new_env=1
fi
if ((new_env)); then
  ((has_gpu)) && def_strong=qwen2.5:7b || def_strong=qwen2.5:3b
  ram_default=cron; ((ram_gb >= 15)) && ram_default=container
  ask DOMAIN "Domain for HTTPS (empty = plain HTTP on the public IP)" ""
  ask ARXIV_QUERY "arXiv query" "$(sed -n 's/^ARXIV_QUERY=//p' .env.example)"
  ask SMALL_MODEL "Small model" qwen2.5:3b
  ask STRONG_MODEL "Strong model" "$def_strong"
  ask COMPUTE_COST_PER_HOUR "Instance price, USD per hour (for cost per question)" 0
  ask DAILY_INGEST "Daily ingest: container | cron | off" "$ram_default"
  ask OLLAMA_URL_DOCKER "Your Ollama server URL (empty = local Ollama on this box)" ""
fi
for key in DOMAIN ARXIV_QUERY SMALL_MODEL STRONG_MODEL COMPUTE_COST_PER_HOUR OLLAMA_URL_DOCKER; do
  [[ -n ${!key+x} ]] && set_env "$key" "${!key}"
done
# SearxNG refuses to start without a secret; never keep the example placeholder.
searx=$(sed -n 's/^SEARXNG_SECRET=//p' .env | tail -n1)
if [[ -z $searx || $searx == change-me ]]; then
  set_env SEARXNG_SECRET "$(openssl rand -hex 32)"
fi
# Optional basic auth for the operator pages (dashboard data, traces, feedback export, API docs);
# without it they stay blocked (ADMIN_AUTH=off -> 404 in deploy/Caddyfile).
if [[ -n ${ADMIN_PASSWORD:-} ]]; then
  hash=$(docker run --rm caddy:2.10.2-alpine caddy hash-password --plaintext "$ADMIN_PASSWORD")
  set_env ADMIN_AUTH on
  set_env ADMIN_USER "${ADMIN_USER:-admin}"
  set_env ADMIN_PASSWORD_HASH "'$hash'"   # single quotes: compose must not expand the '$' in bcrypt hashes
elif [[ -z $(sed -n "s/^ADMIN_PASSWORD_HASH=//p" .env | tail -n1 | tr -d "'\"") ]]; then
  set_env ADMIN_AUTH off   # no hash: operator pages blocked (ADMIN_AUTH=on would stop Caddy from starting)
fi
set_env USE_GPU "$has_gpu"
# A local Ollama (profile local-llm) runs only when no remote Ollama server is configured.
local_llm=""
[[ -z $(sed -n 's/^OLLAMA_URL_DOCKER=//p' .env | tail -n1) ]] && local_llm=local-llm
case ${DAILY_INGEST:-} in
  container) set_env COMPOSE_PROFILES "ingest${local_llm:+,$local_llm}" ;;
  cron|off) set_env COMPOSE_PROFILES "$local_llm" ;;
  "") ;;
  *) echo "DAILY_INGEST must be container, cron or off" >&2; exit 1 ;;
esac
chown "$APP_USER:$APP_USER" .env
chmod 600 .env
mkdir -p results && chown "$APP_USER:$APP_USER" results

compose_files=(-f docker-compose.yml -f deploy/docker-compose.prod.yml)
((has_gpu)) && compose_files+=(-f docker-compose.gpu.yml)
dc() { docker compose "${compose_files[@]}" "$@"; }

# Nightly ingest that only runs GROBID while it is needed.
if [[ ${DAILY_INGEST:-} == cron ]]; then
  step "nightly ingest cron (03:30 UTC)"
  cat >/etc/cron.d/paperqa-ingest <<EOF
# paperqa: ingest new arXiv papers, GROBID only up while ingesting. Logs: journalctl -t paperqa-ingest
30 3 * * * root cd $APP_DIR && (docker compose ${compose_files[*]} --profile ingest run --rm ingest --new-only; docker compose ${compose_files[*]} --profile ingest stop grobid) 2>&1 | logger -t paperqa-ingest
EOF
elif [[ ${DAILY_INGEST:-} == container || ${DAILY_INGEST:-} == off ]]; then
  rm -f /etc/cron.d/paperqa-ingest
fi

# ---------------------------------------------------------------- start
step "start the stack (first build takes a few minutes)"
USE_GPU=$has_gpu bash deploy/remote-deploy.sh

step "pull LLMs (ollama-pull; ~2-7 GB the first time)"
pull_cid=$(dc ps -aq ollama-pull | head -n1)
if [[ -n $pull_cid ]]; then
  rc=$(docker wait "$pull_cid")
  [[ $rc == 0 ]] || { dc logs --tail 50 ollama-pull; echo "ollama-pull failed" >&2; exit 1; }
fi

# ---------------------------------------------------------------- corpus
step "corpus"
indexed=$(dc exec -T postgres psql -U paperqa -d paperqa -tAc \
  "SELECT count(*) FROM papers WHERE status = 'indexed'" 2>/dev/null | tr -d '[:space:]' || true)
if [[ ${indexed:-0} =~ ^[0-9]+$ ]] && ((${indexed:-0} > 0)); then
  echo "$indexed papers already indexed - nothing to do"
elif [[ -n ${SNAPSHOT_SOURCE:-} ]]; then
  if [[ $SNAPSHOT_SOURCE == s3://* ]] && ! command -v aws >/dev/null; then
    snap install aws-cli --classic
  fi
  GH_REPO=${GH_REPO:-} bash scripts/snapshot_restore.sh "$SNAPSHOT_SOURCE"
else
  cat <<EOF
No corpus yet. Either restore a snapshot (minutes):
  cd $APP_DIR && sudo SNAPSHOT_SOURCE=gh-release:<tag> GH_REPO=<owner>/<repo> bash deploy/ec2-bootstrap.sh
  # or: bash scripts/snapshot_restore.sh gh-release:<tag>
or ingest from scratch (~1 h+ for 400 papers; GROBID is CPU-bound):
  cd $APP_DIR && docker compose ${compose_files[*]} --profile ingest run --rm ingest --max-papers 5   # smoke test
  cd $APP_DIR && docker compose ${compose_files[*]} --profile ingest run --rm ingest
EOF
fi

# ---------------------------------------------------------------- summary
domain=$(sed -n 's/^DOMAIN=//p' .env | tail -n1)
public_ip=$(curl -fsS -m 3 https://checkip.amazonaws.com 2>/dev/null || echo '<public-ip>')
cat <<EOF

Done.
  URL:        ${domain:+https://$domain}${domain:-http://$public_ip}
  Health:     curl -s ${domain:+https://$domain}${domain:-http://$public_ip}/health
  Compose:    cd $APP_DIR && docker compose ${compose_files[*]} ps
  GitHub Actions secrets for deploy.yml:
    EC2_HOST=${domain:-$public_ip}   EC2_USER=$APP_USER   EC2_SSH_KEY=<private key for $APP_USER>
    EC2_KNOWN_HOSTS=\$(ssh-keyscan -t ed25519 ${domain:-$public_ip})
  ($APP_USER was added to the docker group; log out and back in before running docker without sudo.)
EOF
