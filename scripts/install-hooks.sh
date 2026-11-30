#!/usr/bin/env bash
# Install scripts/check-leaks.sh as git hooks in this clone:
#   pre-commit  bash scripts/check-leaks.sh --no-history   (files that would be committed)
#   pre-push    bash scripts/check-leaks.sh                (files + every commit on every ref)
#
#   bash scripts/install-hooks.sh          # refuses to replace hooks it did not write
#   bash scripts/install-hooks.sh --force  # replace them anyway
# Bypass once (not recommended): git commit --no-verify / git push --no-verify.
set -euo pipefail

force=0
[[ ${1:-} == --force ]] && force=1

root=$(git rev-parse --show-toplevel)
hooks=$(git rev-parse --git-path hooks)
[[ $hooks = /* || $hooks =~ ^[A-Za-z]: ]] || hooks="$root/$hooks"
mkdir -p "$hooks"
marker="# installed by scripts/install-hooks.sh"

install_hook() {
  local name=$1 args=$2 path="$hooks/$1"
  if [[ -e $path ]] && ! grep -qF "$marker" "$path" && [[ $force != 1 ]]; then
    echo "$path exists and was not written by this script; re-run with --force to replace it" >&2
    return 1
  fi
  cat >"$path" <<EOF
#!/usr/bin/env bash
$marker
exec bash "\$(git rev-parse --show-toplevel)/scripts/check-leaks.sh"${args:+ $args}
EOF
  chmod +x "$path"
  echo "installed $name hook"
}

install_hook pre-commit "--no-history"
install_hook pre-push ""
