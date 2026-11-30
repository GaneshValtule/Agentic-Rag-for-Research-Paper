#!/usr/bin/env bash
# Point the deployed function at another index bundle (used by .github/workflows/index-daily.yml).
#   bash deploy/aws/set-index.sh <index-tag> <bundle-url> <sha256>
# Re-uses the deployed template and every other parameter (secrets stay where they are), so no
# S3 bucket, no rebuild and no secret values are needed. The env change makes the next cold start
# download the new bundle.
#
# Refuses to run while the budget kill switch has the function stopped (reserved concurrency 0)
# unless ALLOW_KILLED=1, and re-applies the kill switch if it fired during the update.
set -euo pipefail
[[ $# -eq 3 ]] || { echo "usage: $0 <index-tag> <bundle-url> <sha256>" >&2; exit 2; }
tag=$1 url=$2 sha=$3
APP_NAME=${APP_NAME:-researchpaper-agentic-rag}
export AWS_REGION=${AWS_REGION:-us-east-1}
export AWS_DEFAULT_REGION=$AWS_REGION
# shellcheck source=deploy/aws/killswitch_lib.sh
source "$(dirname "$0")/killswitch_lib.sh"

killswitch_guard

keys=$(aws cloudformation describe-stacks --stack-name "$APP_NAME" \
  --query 'Stacks[0].Parameters[].ParameterKey' --output text)
params=()
for k in $keys; do
  case $k in
    IndexVersion) params+=("ParameterKey=$k,ParameterValue=$tag") ;;
    IndexUrl) params+=("ParameterKey=$k,ParameterValue=$url") ;;
    IndexSha256) params+=("ParameterKey=$k,ParameterValue=$sha") ;;
    *) params+=("ParameterKey=$k,UsePreviousValue=true") ;;
  esac
done

killswitch_mark
aws cloudformation update-stack --stack-name "$APP_NAME" --use-previous-template \
  --capabilities CAPABILITY_IAM CAPABILITY_AUTO_EXPAND --parameters "${params[@]}" >/dev/null
aws cloudformation wait stack-update-complete --stack-name "$APP_NAME"
killswitch_reassert
echo "function now serves $tag"
