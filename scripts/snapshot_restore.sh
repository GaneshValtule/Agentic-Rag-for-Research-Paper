#!/usr/bin/env bash
# Load a corpus snapshot (from snapshot_create.sh) into Postgres and Qdrant instead of re-ingesting.
#
#   scripts/snapshot_restore.sh snapshots/<tag>/paperqa-snapshot.tar.gz    # local file
#   scripts/snapshot_restore.sh gh-release:data-v1                          # GitHub Release asset paperqa-snapshot.tar.gz
#   scripts/snapshot_restore.sh gh-release:data-v1/other-name.tar.gz        # ... with another asset name
#   scripts/snapshot_restore.sh s3://my-bucket/paperqa/data-v1.tar.gz       # S3 (aws cli + credentials)
#   scripts/snapshot_restore.sh https://example.com/paperqa-snapshot.tar.gz # any URL (e.g. presigned S3)
#
# gh-release sources use the gh CLI when present (GH_TOKEN for private repos, GH_REPO to pick
# the repo); without gh they download the public URL and need GH_REPO=owner/repo.
#
# Targets the running compose `postgres` and `qdrant` services of this project (or PG_CONTAINER /
# QDRANT_URL / QDRANT_CONTAINER, see snapshot_lib.sh). Refuses to touch a database or collection
# that already holds data unless FORCE=1: then `papers`/`chunks` are dropped and recreated and the
# Qdrant collection is replaced. Other tables (traces, caches) are left alone.
#
# Env: FORCE=1               overwrite existing data
#      SNAPSHOT_CACHE_DIR    keep downloads here and reuse them (CI caches this directory)
set -euo pipefail

CALLER_PWD=$PWD
# shellcheck source=scripts/snapshot_lib.sh
source "$(dirname "$0")/snapshot_lib.sh"

[[ $# -eq 1 && $1 != -h && $1 != --help ]] || { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
src=$1
FORCE=${FORCE:-0}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cache_dir=${SNAPSHOT_CACHE_DIR:-$work/download}
[[ $cache_dir = /* || $cache_dir =~ ^[A-Za-z]: ]] || cache_dir="$CALLER_PWD/$cache_dir"
mkdir -p "$cache_dir"

# ---- fetch ----
if [[ -f $src || -f $CALLER_PWD/$src ]]; then
  [[ -f $src ]] && archive=$src || archive=$CALLER_PWD/$src
else
  archive="$cache_dir/$(printf '%s' "$src" | tr -c 'A-Za-z0-9._-' '_')"
  [[ $archive == *.tar.gz ]] || archive="$archive.tar.gz"
  if [[ -s $archive ]]; then
    log "using cached download $archive"
  else
    log "downloading $src ..."
    case $src in
      gh-release:*)
        rest=${src#gh-release:}
        rel=${rest%%/*}
        asset=$DEFAULT_ASSET
        [[ $rest == */* ]] && asset=${rest#*/}
        if command -v gh >/dev/null 2>&1; then
          gh release download "$rel" ${GH_REPO:+--repo "$GH_REPO"} --pattern "$asset" --output - >"$archive.part"
        else
          [[ -n ${GH_REPO:-} ]] || die "gh CLI not found; set GH_REPO=owner/repo to download a public release"
          curl -fsSL --retry 3 "https://github.com/$GH_REPO/releases/download/$rel/$asset" >"$archive.part"
        fi
        ;;
      s3://*)
        command -v aws >/dev/null || die "aws CLI not found - needed for s3:// sources"
        aws s3 cp --no-progress "$src" - >"$archive.part"
        ;;
      http://*|https://*)
        curl -fsSL --retry 3 "$src" >"$archive.part"
        ;;
      *) die "not a file and not a known source (gh-release:, s3://, https://): $src" ;;
    esac
    mv "$archive.part" "$archive"
  fi
fi

log "unpacking $(basename "$archive") ..."
tar -xzf "$archive" -C "$work" || die "$archive is not a snapshot archive (tar.gz)"
for f in manifest.env SHA256SUMS pg.dump qdrant.snapshot; do
  [[ -f $work/$f ]] || die "snapshot is missing $f"
done
(cd "$work" && sha256sum -c --quiet SHA256SUMS) || die "checksum mismatch - corrupt download? (delete the cached file and retry)"
m=$work/manifest.env
want_chunks=$(manifest_get "$m" CHUNKS)
want_points=$(manifest_get "$m" POINTS)
snap_collection=$(manifest_get "$m" COLLECTION)
log "snapshot $(manifest_get "$m" TAG) from $(manifest_get "$m" CREATED_AT): $(manifest_get "$m" PAPERS_INDEXED) indexed papers, $want_chunks chunks, $want_points points"

for key in DENSE_MODEL SPARSE_MODEL; do
  have=$(setting "$key" "")
  snap=$(manifest_get "$m" "$key")
  [[ -z $have || $have == "$snap" ]] ||
    warn "$key here is '$have' but the snapshot was embedded with '$snap' - queries will not match the index"
done
[[ $snap_collection == "$COLLECTION" ]] ||
  log "snapshot collection '$snap_collection' will be restored as '$COLLECTION'"

# ---- targets ----
resolve_pg
resolve_qdrant
wait_pg
wait_qdrant

if [[ $(psql_val "SELECT to_regclass('public.papers') IS NOT NULL") == t ]]; then
  n=$(psql_val "SELECT count(*) FROM papers")
  if ((n > 0)) && [[ $FORCE != 1 ]]; then
    die "Postgres already has $n papers. Re-run with FORCE=1 to replace papers/chunks."
  fi
fi
if qdrant_exists; then
  n=$(qdrant_count)
  if ((n > 0)) && [[ $FORCE != 1 ]]; then
    die "Qdrant collection '$COLLECTION' already has $n points. Re-run with FORCE=1 to replace it."
  fi
fi

# ---- restore ----
log "pg_restore papers + chunks ..."
pg pg_restore --dbname="$POSTGRES_DSN" --no-owner --no-privileges --clean --if-exists \
  --single-transaction --exit-on-error <"$work/pg.dump"

log "uploading Qdrant snapshot into '$COLLECTION' ..."
qapi POST "/collections/$COLLECTION/snapshots/upload?priority=snapshot&wait=true" \
  -F "snapshot=@-;filename=restore-upload.snapshot" <"$work/qdrant.snapshot" >/dev/null
# Qdrant keeps the uploaded file in its snapshots dir; drop it so it doesn't hold disk.
qapi DELETE "/collections/$COLLECTION/snapshots/restore-upload.snapshot?wait=true" >/dev/null 2>&1 || true

# ---- verify ----
got_chunks=$(psql_val "SELECT count(*) FROM chunks")
got_points=$(qdrant_count)
[[ $got_chunks == "$want_chunks" ]] || die "Postgres has $got_chunks chunks, snapshot says $want_chunks"
[[ $got_points == "$want_points" ]] || die "Qdrant has $got_points points, snapshot says $want_points"
log "restored: $got_chunks chunks in Postgres, $got_points points in Qdrant"
