#!/usr/bin/env bash
# Kill-switch helpers shared by deploy/aws/deploy.sh and deploy/aws/set-index.sh (source it).
#
# The budget kill switch (template.yaml, KillSwitchFunction) stops the app by setting its reserved
# concurrency to 0. A stack update must never undo that silently:
#   killswitch_guard      refuse to continue while reserved concurrency is 0, unless ALLOW_KILLED=1
#   killswitch_mark       remember "now" before the stack update
#   killswitch_reassert   after the update: if the kill-switch function ran since the mark (an
#                         alert that arrived while CloudFormation was updating the function), set
#                         reserved concurrency to 0 again and fail
# Needs APP_NAME and AWS credentials/region in the environment.

killswitch_guard() {
  local reserved
  aws lambda get-function --function-name "$APP_NAME" >/dev/null 2>&1 || return 0   # first deploy
  reserved=$(aws lambda get-function-concurrency --function-name "$APP_NAME" \
    --query ReservedConcurrentExecutions --output text 2>/dev/null || echo None)
  if [[ $reserved == 0 && ${ALLOW_KILLED:-0} != 1 ]]; then
    echo "::error::The kill switch has set $APP_NAME's reserved concurrency to 0 (a budget alert fired)." >&2
    echo "Find out what cost money first (Billing > Bills). Then re-run with ALLOW_KILLED=1." >&2
    exit 1
  fi
  if [[ $reserved == 0 ]]; then
    echo "::warning::$APP_NAME is stopped by the kill switch; continuing because ALLOW_KILLED=1. It may stay" \
      "stopped after this update; to restart it run 'aws lambda put-function-concurrency --function-name $APP_NAME --reserved-concurrent-executions 1'" \
      "(or delete-function-concurrency when RESERVED_CONCURRENCY=0) once the cost cause is fixed." >&2
  fi
}

killswitch_mark() {
  KILLSWITCH_SINCE_MS=$(( $(date +%s) * 1000 - 60000 ))   # 1 min slack for clock skew
}

killswitch_reassert() {
  local hits
  [[ -n ${KILLSWITCH_SINCE_MS:-} ]] || return 0
  hits=$(aws logs filter-log-events --log-group-name "/aws/lambda/$APP_NAME-kill-switch" \
    --start-time "$KILLSWITCH_SINCE_MS" --filter-pattern '"kill_switch"' \
    --query 'length(events)' --output text 2>/dev/null || echo 0)
  if [[ $hits =~ ^[0-9]+$ ]] && ((hits > 0)); then
    aws lambda put-function-concurrency --function-name "$APP_NAME" --reserved-concurrent-executions 0 >/dev/null
    echo "::error::The kill switch fired during this update; reserved concurrency set back to 0." >&2
    exit 1
  fi
}
