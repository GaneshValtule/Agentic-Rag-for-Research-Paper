#!/usr/bin/env bash
# Deploy the serverless stack without an S3 bucket (run after deploy/aws/build.sh):
#   1. publish the deps layer (onnxruntime + numpy) directly, unless a layer with the same hash exists
#   2. `aws cloudformation deploy` the SAM template (sent inline: < 51,200 bytes, no local artifacts)
#   3. upload function.zip directly with `aws lambda update-function-code`
#   4. smoke-test /health through CloudFront
#
# Required env:   OLLAMA_URL  ORIGIN_VERIFY_SECRET  ADMIN_TOKEN
# Optional env:   APP_NAME (default researchpaper-agentic-rag)  AWS_REGION (default us-east-1)
#                 DOMAIN_NAME  CERTIFICATE_ARN  BUDGET_ALERT_EMAIL  MEMORY_SIZE  DAILY_QUESTION_QUOTA
#                 RESERVED_CONCURRENCY  SMALL_MODEL  STRONG_MODEL  FEEDBACK_TTL_DAYS
#                 (unset optional values: template default on the first deploy, the previous
#                 value afterwards; DAILY_QUESTION_QUOTA=0 pauses /ask)
#                 INDEX_URL INDEX_VERSION INDEX_SHA256   (default: newest index-* release of GH_REPO)
#                 GH_REPO=owner/repo (default: from `gh repo view`)
#                 ALLOW_KILLED=1  deploy even though the kill switch has stopped the function
#                 PERMISSIONS_BOUNDARY_ARN  boundary for the stack's roles (default: the
#                   <APP_NAME>-boundary policy created by github-oidc.yaml; set it to "" to deploy
#                   without one, e.g. as an administrator who never created the -github stack)
#
# Never prints the secret values. Needs: aws CLI v2, gh (for the index lookup), curl.
set -euo pipefail
cd "$(dirname "$0")/../.."

APP_NAME=${APP_NAME:-researchpaper-agentic-rag}
export AWS_REGION=${AWS_REGION:-us-east-1}
export AWS_DEFAULT_REGION=$AWS_REGION
OUT=build/lambda
for v in OLLAMA_URL ORIGIN_VERIFY_SECRET ADMIN_TOKEN; do
  [[ -n ${!v:-} ]] || { echo "$v is not set" >&2; exit 2; }
done
[[ -f $OUT/function.zip && -f $OUT/deps-layer.zip ]] || { echo "run deploy/aws/build.sh first" >&2; exit 2; }

# ---- kill switch guard ------------------------------------------------------------------------
# Refuses while reserved concurrency is 0 (unless ALLOW_KILLED=1); see killswitch_lib.sh.
# shellcheck source=deploy/aws/killswitch_lib.sh
source deploy/aws/killswitch_lib.sh
killswitch_guard

# ---- index bundle (newest index-* release) -------------------------------------------------------
if [[ -z ${INDEX_URL:-} ]]; then
  GH_REPO=${GH_REPO:-$(gh repo view --json nameWithOwner -q .nameWithOwner)}
  INDEX_VERSION=$(gh release list --repo "$GH_REPO" --limit 100 --json tagName -q '.[].tagName' |
    grep -E '^index-[0-9]{8}' | sort -r | head -n1 || true)
  [[ -n $INDEX_VERSION ]] || { echo "no index-YYYYMMDD release in $GH_REPO yet - run 'make publish-index' first" >&2; exit 1; }
  INDEX_URL="https://github.com/$GH_REPO/releases/download/$INDEX_VERSION/index-bundle.tar.gz"
  INDEX_SHA256=$(gh release download "$INDEX_VERSION" --repo "$GH_REPO" --pattern 'index-bundle.tar.gz.sha256' --output - |
    cut -d' ' -f1)
fi
echo "index: $INDEX_VERSION"

# ---- 1. deps layer ------------------------------------------------------------------------------
layer_name="$APP_NAME-deps"
hash=$(cat "$OUT/deps.hash")
layer_arn=$(aws lambda list-layer-versions --layer-name "$layer_name" \
  --query "LayerVersions[?Description=='deps $hash'] | [0].LayerVersionArn" --output text 2>/dev/null || echo None)
if [[ -z $layer_arn || $layer_arn == None ]]; then
  echo "publishing layer $layer_name (deps $hash)"
  layer_arn=$(aws lambda publish-layer-version --layer-name "$layer_name" --description "deps $hash" \
    --zip-file "fileb://$OUT/deps-layer.zip" --compatible-runtimes python3.12 \
    --compatible-architectures "${LAMBDA_ARCH:-arm64}" --query LayerVersionArn --output text)
else
  echo "reusing layer $layer_arn"
fi

# ---- 2. stack -----------------------------------------------------------------------------------
params=(
  "AppName=$APP_NAME"
  "DepsLayerArn=$layer_arn"
  "OllamaUrl=$OLLAMA_URL"
  "OriginVerifySecret=$ORIGIN_VERIFY_SECRET"
  "AdminToken=$ADMIN_TOKEN"
  "IndexUrl=$INDEX_URL"
  "IndexVersion=$INDEX_VERSION"
  "IndexSha256=${INDEX_SHA256:-}"
  "DomainName=${DOMAIN_NAME:-}"
  "CertificateArn=${CERTIFICATE_ARN:-}"
  "BudgetAlertEmail=${BUDGET_ALERT_EMAIL:-}"
)
if [[ -z ${PERMISSIONS_BOUNDARY_ARN+set} ]]; then
  account=$(aws sts get-caller-identity --query Account --output text)
  PERMISSIONS_BOUNDARY_ARN="arn:aws:iam::$account:policy/$APP_NAME-boundary"
fi
params+=("PermissionsBoundaryArn=$PERMISSIONS_BOUNDARY_ARN")
[[ -n ${MEMORY_SIZE:-} ]] && params+=("MemorySize=$MEMORY_SIZE")
[[ -n ${DAILY_QUESTION_QUOTA:-} ]] && params+=("DailyQuestionQuota=$DAILY_QUESTION_QUOTA")
[[ -n ${FEEDBACK_TTL_DAYS:-} ]] && params+=("FeedbackTtlDays=$FEEDBACK_TTL_DAYS")
[[ -n ${RESERVED_CONCURRENCY:-} ]] && params+=("ReservedConcurrency=$RESERVED_CONCURRENCY")
[[ -n ${SMALL_MODEL:-} ]] && params+=("SmallModel=$SMALL_MODEL")
[[ -n ${STRONG_MODEL:-} ]] && params+=("StrongModel=$STRONG_MODEL")

echo "deploying stack $APP_NAME in $AWS_REGION"
killswitch_mark
aws cloudformation deploy \
  --stack-name "$APP_NAME" \
  --template-file deploy/aws/template.yaml \
  --capabilities CAPABILITY_IAM CAPABILITY_AUTO_EXPAND \
  --no-fail-on-empty-changeset \
  --tags "app=$APP_NAME" \
  --parameter-overrides "${params[@]}" >/dev/null
killswitch_reassert

# ---- 3. code ------------------------------------------------------------------------------------
echo "uploading function.zip"
aws lambda update-function-code --function-name "$APP_NAME" --zip-file "fileb://$OUT/function.zip" \
  --architectures "${LAMBDA_ARCH:-arm64}" --query CodeSha256 --output text
aws lambda wait function-updated-v2 --function-name "$APP_NAME"

# ---- 4. smoke test ------------------------------------------------------------------------------
url=$(aws cloudformation describe-stacks --stack-name "$APP_NAME" \
  --query "Stacks[0].Outputs[?OutputKey=='PublicUrl'].OutputValue" --output text)
echo "public url: $url"
[[ -n ${GITHUB_OUTPUT:-} ]] && echo "url=$url" >>"$GITHUB_OUTPUT"
for i in $(seq 1 30); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 60 "$url/health" || true)
  [[ $code == 200 ]] && { echo "health: 200"; exit 0; }
  echo "health: ${code:-none} (attempt $i), retrying ..."
  sleep 10
done
echo "health check failed" >&2
exit 1
