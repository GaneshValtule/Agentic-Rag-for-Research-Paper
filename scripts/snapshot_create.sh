#!/usr/bin/env bash
# Pack the indexed corpus into one file, so CI and new servers can skip the ~1 h ingest.
#
#   scripts/snapshot_create.sh                                   # -> snapshots/<tag>/paperqa-snapshot.tar.gz
#   scripts/snapshot_create.sh --out /tmp/snaps --tag v1
#   scripts/snapshot_create.sh --tag data-v1 --publish gh-release:data-v1   # GitHub Release asset (needs gh, logged in)
#   scripts/snapshot_create.sh --publish s3://my-bucket/paperqa/data-v1.tar.gz  # S3 (needs aws cli + credentials)
#
# Contents of the tarball:
#   pg.dump          pg_dump --format=custom of the `papers` and `chunks` tables (schema + data + indexes)
#   qdrant.snapshot  Qdrant collection snapshot (POST /collections/{name}/snapshots), points + payload + index config
#   manifest.json    counts, models, versions, git sha (human readable; also the release notes)
#   manifest.env     the same as KEY=value, read by snapshot_restore.sh
#   SHA256SUMS       checksums of the two data files
#
# Read-only on the databases. The only server-side write is the temporary Qdrant snapshot file,
# which is deleted after download. Take snapshots when no ingest is running: the script warns
# when Postgres chunk rows and Qdrant points disagree (a sign of an ingest in progress) and
# --strict turns that into an error.
set -euo pipefail

CALLER_PWD=$PWD
# shellcheck source=scripts/snapshot_lib.sh
source "$(dirname "$0")/snapshot_lib.sh"

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

out_dir=snapshots
tag=$(date -u +%Y%m%d-%H%M%S)
publish=""
strict=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --out) out_dir=$2; shift 2 ;;
    --tag) tag=$2; shift 2 ;;
    --publish) publish=$2; shift 2 ;;
    --strict) strict=1; shift ;;
    -h|--help) usage 0 ;;
    *) log "unknown argument: $1"; usage 2 ;;
  esac
done
[[ $out_dir = /* || $out_dir =~ ^[A-Za-z]: ]] || out_dir="$CALLER_PWD/$out_dir"
[[ $tag =~ ^[A-Za-z0-9._-]+$ ]] || die "--tag may only contain letters, digits, '.', '_' and '-'"

resolve_pg
resolve_qdrant
wait_pg
wait_qdrant
qdrant_exists || die "Qdrant collection '$COLLECTION' does not exist"

work=$(mktemp -d)
snap_name=""
cleanup() {
  if [[ -n $snap_name ]]; then
    qapi DELETE "/collections/$COLLECTION/snapshots/$snap_name?wait=true" >/dev/null 2>&1 ||
      warn "could not delete server-side snapshot $snap_name"
  fi
  rm -rf "$work"
}
trap cleanup EXIT

# ---- consistency check ----
papers_total=$(psql_val "SELECT count(*) FROM papers")
papers_indexed=$(psql_val "SELECT count(*) FROM papers WHERE status = 'indexed'")
papers_pending=$(psql_val "SELECT count(*) FROM papers WHERE status NOT IN ('indexed', 'failed')")
chunks_before=$(psql_val "SELECT count(*) FROM chunks")
points_before=$(qdrant_count)
log "papers: $papers_total total, $papers_indexed indexed, $papers_pending pending; chunks: $chunks_before; qdrant points: $points_before"
problems=()
[[ $chunks_before == "$points_before" ]] || problems+=("Postgres has $chunks_before chunk rows but Qdrant has $points_before points")
[[ $papers_pending == 0 ]] || problems+=("$papers_pending papers are not finished (status new/downloaded/parsed)")
if ((${#problems[@]})); then
  for p in "${problems[@]}"; do warn "$p"; done
  warn "is an ingest running? A snapshot taken now may not match itself."
  ((strict == 0)) || die "--strict: refusing to snapshot an inconsistent corpus"
fi

# ---- Postgres ----
log "pg_dump papers + chunks ..."
pg pg_dump "$POSTGRES_DSN" --format=custom --compress=6 --no-owner --no-privileges \
  --table=public.papers --table=public.chunks >"$work/pg.dump"
pg_server=$(psql_val "SHOW server_version")

# ---- Qdrant ----
log "creating Qdrant snapshot of '$COLLECTION' ..."
resp=$(qapi POST "/collections/$COLLECTION/snapshots?wait=true")
snap_name=$(printf '%s' "$resp" | sed -n 's/.*"name":"\([^"]*\)".*/\1/p')
[[ -n $snap_name ]] || die "unexpected Qdrant response: $resp"
log "downloading $snap_name ..."
qapi GET "/collections/$COLLECTION/snapshots/$snap_name" >"$work/qdrant.snapshot"
qapi DELETE "/collections/$COLLECTION/snapshots/$snap_name?wait=true" >/dev/null && snap_name=""
qdrant_version=$(qapi GET / | sed -n 's/.*"version":"\([^"]*\)".*/\1/p')

# Counts as of now, so a restore can verify exactly what it got.
chunks=$(psql_val "SELECT count(*) FROM chunks")
points=$(qdrant_count)
[[ $chunks == "$chunks_before" && $points == "$points_before" ]] ||
  warn "counts changed while snapshotting (chunks $chunks_before -> $chunks, points $points_before -> $points)"

# ---- manifest ----
git_sha=$(git rev-parse --verify -q HEAD 2>/dev/null || echo unknown)
dense_model=$(setting DENSE_MODEL BAAI/bge-small-en-v1.5)
sparse_model=$(setting SPARSE_MODEL Qdrant/bm25)
created=$(date -u +%Y-%m-%dT%H:%M:%SZ)
(cd "$work" && sha256sum pg.dump qdrant.snapshot >SHA256SUMS)

cat >"$work/manifest.env" <<EOF
FORMAT=1
TAG=$tag
CREATED_AT=$created
GIT_SHA=$git_sha
COLLECTION=$COLLECTION
QDRANT_VERSION=$qdrant_version
POSTGRES_SERVER_VERSION=$pg_server
DENSE_MODEL=$dense_model
SPARSE_MODEL=$sparse_model
PAPERS_TOTAL=$papers_total
PAPERS_INDEXED=$papers_indexed
CHUNKS=$chunks
POINTS=$points
EOF
cat >"$work/manifest.json" <<EOF
{
  "format": 1,
  "tag": "$tag",
  "created_at": "$created",
  "git_sha": "$git_sha",
  "collection": "$COLLECTION",
  "qdrant_version": "$qdrant_version",
  "postgres_server_version": "$pg_server",
  "dense_model": "$dense_model",
  "sparse_model": "$sparse_model",
  "papers_total": $papers_total,
  "papers_indexed": $papers_indexed,
  "chunks": $chunks,
  "points": $points
}
EOF

mkdir -p "$out_dir/$tag"
out_file="$out_dir/$tag/$DEFAULT_ASSET"
tar -C "$work" -czf "$out_file" manifest.json manifest.env SHA256SUMS pg.dump qdrant.snapshot
size=$(wc -c <"$out_file" | tr -d ' ')
log "wrote $out_file ($((size / 1024 / 1024)) MiB)"

# ---- publish ----
case $publish in
  "") ;;
  gh-release:*)
    rel=${publish#gh-release:}
    command -v gh >/dev/null || die "gh CLI not found (https://cli.github.com) - needed for gh-release publishing"
    ((size < 2 * 1024 * 1024 * 1024)) || die "GitHub release assets must be < 2 GiB; use S3"
    if ! gh release view "$rel" >/dev/null 2>&1; then
      gh release create "$rel" --title "Data snapshot $rel" --notes-file "$work/manifest.json" --latest=false
    fi
    gh release upload "$rel" "$out_file" --clobber
    log "published to GitHub release '$rel'. Set the repository variable SNAPSHOT_SOURCE=gh-release:$rel"
    ;;
  s3://*)
    command -v aws >/dev/null || die "aws CLI not found - needed for S3 publishing"
    dest=$publish
    [[ $dest == */ ]] && dest="$dest$tag.tar.gz"
    aws s3 cp "$out_file" "$dest"
    log "published to $dest. Set the repository variable SNAPSHOT_SOURCE=$dest"
    ;;
  *) die "--publish must be gh-release:<tag> or s3://bucket/key" ;;
esac

printf '%s\n' "$out_file"
