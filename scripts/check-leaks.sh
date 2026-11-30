#!/usr/bin/env bash
# Fail if the private LLM server address (or another local secret) appears in anything that would
# be committed or pushed. Usable locally, as a git hook (scripts/install-hooks.sh) and in CI.
#
#   bash scripts/check-leaks.sh                # working tree + full history
#   bash scripts/check-leaks.sh --no-history   # working tree only (pre-commit hook)
#
# Values come from the environment, else from .env (never committed):
#   OLLAMA_URL, OLLAMA_URL_DOCKER   -> the full URL, its hostname and its registrable domain
#   SEARXNG_SECRET                  -> the value itself
# Values that are local-only (localhost, 127.x, host.docker.internal, the compose service names),
# equal to the .env.example placeholder, or shorter than 8 characters are skipped.
#
# Searched, case-insensitively and including binary files:
#   - every file git would commit: tracked + untracked-not-ignored (git ls-files -co --exclude-standard)
#   - if any commit exists: every commit on every ref (git log -p --all --text)
# Output is file:line (or commit + file for history) only; the secret values are never printed.
# Exit 0 = clean (or nothing to check), 1 = found, 2 = usage error.
set -euo pipefail

history=1
case ${1:-} in
  "") ;;
  --no-history) history=0 ;;
  -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "usage: $0 [--no-history]" >&2; exit 2 ;;
esac

root=$(git rev-parse --show-toplevel)
cd "$root"

# KEY=value from a dotenv file: last assignment wins, quotes and CR stripped. Never echoed.
dotenv() {
  [[ -f $2 ]] || return 0
  sed -n "s/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}$1[[:space:]]*=[[:space:]]*//p" "$2" | tail -n1 |
    tr -d '\r' | sed -e 's/[[:space:]]*$//' -e "s/^'\(.*\)'$/\1/" -e 's/^"\(.*\)"$/\1/'
}

lower() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }

value() {   # env first, then .env
  local v=${!1:-}
  [[ -n $v ]] || v=$(dotenv "$1" .env)
  printf '%s' "$v"
}

shared_suffix() {   # domains where many unrelated hosts live: only the full host is sensitive
  case $1 in
    trycloudflare.com|cfargotunnel.com|ngrok.io|ngrok.app|ngrok-free.app|ngrok-free.dev|loca.lt|\
    sslip.io|nip.io|duckdns.org|github.io|cloudfront.net|amazonaws.com|on.aws|azurewebsites.net|\
    herokuapp.com|vercel.app|netlify.app|pages.dev|workers.dev|ts.net|tailscale.net|example.com) return 0 ;;
  esac
  return 1
}

local_host() {
  case $1 in
    ""|localhost|*.localhost|127.*|0.0.0.0|::1|host.docker.internal|ollama|searxng|api|postgres|qdrant|grobid) return 0 ;;
  esac
  return 1
}

patterns=$(mktemp)
chmod 600 "$patterns"
trap 'rm -f "$patterns"' EXIT

add() {   # add one pattern unless it is too short or a public placeholder
  local v=$1 placeholder=${2:-}
  [[ ${#v} -ge 8 || ($# -ge 3 && ${#v} -ge 4) ]] || return 0
  [[ -z $placeholder || $(lower "$v") != "$(lower "$placeholder")" ]] || return 0
  printf '%s\n' "$v" >>"$patterns"
}

for key in OLLAMA_URL OLLAMA_URL_DOCKER; do
  url=$(value "$key")
  [[ -n $url ]] || continue
  placeholder=$(dotenv "$key" .env.example)
  [[ $(lower "$url") != "$(lower "$placeholder")" ]] || continue
  rest=${url#*://}; rest=${rest%%/*}; rest=${rest##*@}
  if [[ $rest == \[* ]]; then host=${rest#[}; host=${host%%]*}; else host=${rest%%:*}; fi
  host=$(lower "$host")
  local_host "$host" && continue
  add "${url%/}" "$placeholder"
  add "$host" "" host
  # registrable domain (heuristic): last two labels, three for ccTLD second levels like co.in
  if [[ ! $host =~ ^[0-9.]+$ && ! $host =~ : && $host == *.*.* ]]; then
    IFS=. read -r -a labels <<<"$host"
    n=${#labels[@]}
    domain="${labels[n-2]}.${labels[n-1]}"
    if [[ ${labels[n-1]} =~ ^[a-z]{2}$ && ${labels[n-2]} =~ ^(co|com|ac|org|net|gov|edu|nic|res|gen|firm|ind|ltd|plc)$ ]]; then
      domain="${labels[n-3]}.$domain"
    fi
    if [[ $domain != "$host" ]] && ! shared_suffix "$domain"; then add "$domain" "" domain; fi
  fi
done

secret=$(value SEARXNG_SECRET)
[[ -z $secret ]] || add "$secret" "$(dotenv SEARXNG_SECRET .env.example)"

sort -u -o "$patterns" "$patterns"
count=$(grep -c . "$patterns" || true)
if [[ $count -eq 0 ]]; then
  echo "check-leaks: nothing to check (no OLLAMA_URL / SEARXNG_SECRET in the environment or .env)"
  exit 0
fi

files=$(git ls-files -co --exclude-standard | wc -l | tr -d ' ')
found=0

# Working tree: what `git add -A` would commit. Binary files are searched too.
hits=$(git grep --untracked -i -F -n -f "$patterns" -- . 2>/dev/null |
  sed -E 's/^Binary file (.*) matches$/\1 (binary)/; t; s/^([^:]*):([0-9]+):.*/\1:\2/' || true)
if [[ -n $hits ]]; then
  echo "check-leaks: private value found in files that would be committed:"
  printf '%s\n' "$hits" | sed 's/^/  /'
  found=1
fi

commits=0
if [[ $history == 1 ]] && git rev-parse -q --verify HEAD >/dev/null 2>&1; then
  commits=$(git rev-list --all | wc -l | tr -d ' ')
  hist=$(git log -p --all --text --no-color --no-ext-diff --format='commit %H' |
    PATTERNS_FILE=$patterns awk '
      BEGIN { while ((getline p < ENVIRON["PATTERNS_FILE"]) > 0) if (p != "") pats[tolower(p)] = 1 }
      /^commit [0-9a-f]+$/ { c = substr($2, 1, 12); f = "(message)"; next }
      /^\+\+\+ b\// { f = substr($0, 7); next }
      /^diff --git / { f = $NF; sub(/^b\//, "", f); next }
      { l = tolower($0); for (p in pats) if (index(l, p)) { k = c " " f; if (!(k in seen)) { seen[k] = 1; print "  commit " c " file " f } } }')
  if [[ -n $hist ]]; then
    echo "check-leaks: private value found in git history (rewrite it before pushing):"
    printf '%s\n' "$hist"
    found=1
  fi
fi

if [[ $found -eq 1 ]]; then
  echo "check-leaks: FAIL ($count value(s) checked)" >&2
  exit 1
fi
echo "check-leaks: ok ($count value(s) checked in $files file(s)$([[ $history == 1 ]] && echo ", $commits commit(s)"))"
