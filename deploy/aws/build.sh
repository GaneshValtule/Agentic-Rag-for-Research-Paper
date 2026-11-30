#!/usr/bin/env bash
# Build the Lambda artifacts (arm64, python3.12) with no S3 bucket involved:
#
#   build/lambda/deps-layer.zip   onnxruntime + numpy under python/   -> published as a layer version
#   build/lambda/function.zip     every other dependency + paperqa + run.sh
#   build/lambda/deps.hash        identifies the layer contents (deploy.sh reuses a matching layer)
#
# Each zip must be < 50 MB (direct-upload limit of UpdateFunctionCode / PublishLayerVersion) and
# everything together, plus the Web Adapter layer, < 250 MB unzipped (Lambda limit). Checked below.
#
#   bash deploy/aws/build.sh            # needs uv (https://docs.astral.sh/uv/) and python3
set -euo pipefail
cd "$(dirname "$0")/../.."

ARCH=${LAMBDA_ARCH:-arm64}
case $ARCH in
  arm64) PLATFORM=aarch64-manylinux_2_28 ;;
  x86_64) PLATFORM=x86_64-manylinux_2_28 ;;
  *) echo "LAMBDA_ARCH must be arm64 or x86_64" >&2; exit 2 ;;
esac
PY=${PYTHON:-python3}
command -v "$PY" >/dev/null || PY=python
OUT=build/lambda
REQ=deploy/aws/requirements-lambda.txt
LAYER_PACKAGES='^(onnxruntime|numpy)'
MAX_ZIP=$((50 * 1000 * 1000))
MAX_UNZIPPED=$((240 * 1024 * 1024))   # 250 MB minus headroom for the Web Adapter layer

rm -rf "$OUT"
mkdir -p "$OUT/all" "$OUT/layer/python" "$OUT/function"

echo "==> dependencies ($PLATFORM, python 3.12)"
uv pip install --quiet --target "$OUT/all" --python-version 3.12 --python-platform "$PLATFORM" \
  --only-binary :all: -r "$REQ"
echo "==> paperqa (no deps)"
uv pip install --quiet --target "$OUT/all" --python-version 3.12 --python-platform "$PLATFORM" \
  --no-deps .

echo "==> trim"
(
  cd "$OUT/all"
  rm -rf onnxruntime/transformers onnxruntime/tools onnxruntime/quantization onnxruntime/datasets onnxruntime/backend
  find . -type d \( -name tests -o -name test -o -name __pycache__ \) -prune -exec rm -rf {} +
  find . \( -name '*.pyi' -o -name '*.pxd' \) -delete
)

echo "==> split layer / function"
for entry in "$OUT"/all/*; do
  name=$(basename "$entry")
  if [[ $name =~ $LAYER_PACKAGES ]]; then
    mv "$entry" "$OUT/layer/python/"
  else
    mv "$entry" "$OUT/function/"
  fi
done
cp deploy/aws/run.sh "$OUT/function/run.sh"

# Zip with fixed permissions (run.sh must be executable) and fixed timestamps (stable hashes).
"$PY" - "$OUT" <<'EOF'
import os, sys, zipfile
out = sys.argv[1]
for src, dest in (("layer", "deps-layer.zip"), ("function", "function.zip")):
    root = os.path.join(out, src)
    with zipfile.ZipFile(os.path.join(out, dest), "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for d, dirs, files in os.walk(root):
            dirs.sort()
            for f in sorted(files):
                p = os.path.join(d, f)
                arc = os.path.relpath(p, root).replace(os.sep, "/")
                info = zipfile.ZipInfo(arc, date_time=(2020, 1, 1, 0, 0, 0))
                info.external_attr = (0o100755 if arc == "run.sh" else 0o100644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                with open(p, "rb") as fh:
                    z.writestr(info, fh.read(), compresslevel=9)
EOF

# The layer is identified by what went into it, so deploys only publish a new one when deps change.
{
  echo "$ARCH $PLATFORM"
  grep -vE '^\s*(#|$)' "$REQ"
  find "$OUT/layer/python" -maxdepth 1 -name '*.dist-info' -printf '%f\n' | sort
} | sha256sum | cut -c1-16 >"$OUT/deps.hash"

size() { wc -c <"$1" | tr -d ' '; }
layer_zip=$(size "$OUT/deps-layer.zip")
fn_zip=$(size "$OUT/function.zip")
unzipped=$(du -sb "$OUT/layer" "$OUT/function" | awk '{s += $1} END {print s}')
awk -v l="$layer_zip" -v f="$fn_zip" -v u="$unzipped" -v h="$(cat "$OUT/deps.hash")" 'BEGIN {
  printf "deps-layer.zip %6.1f MB\nfunction.zip   %6.1f MB\nunzipped total %6.1f MB\ndeps hash      %s\n", l/1e6, f/1e6, u/1048576, h }'
((layer_zip < MAX_ZIP)) || { echo "deps-layer.zip exceeds 50 MB" >&2; exit 1; }
((fn_zip < MAX_ZIP)) || { echo "function.zip exceeds 50 MB" >&2; exit 1; }
((unzipped < MAX_UNZIPPED)) || { echo "unzipped size exceeds the Lambda limit" >&2; exit 1; }
rm -rf "$OUT/all"
