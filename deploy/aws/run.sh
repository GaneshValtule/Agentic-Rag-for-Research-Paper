#!/bin/bash
# Lambda handler script: the Lambda Web Adapter (AWS_LAMBDA_EXEC_WRAPPER=/opt/bootstrap) runs this,
# waits for the readiness path on AWS_LWA_PORT, then proxies invocations (streamed) to uvicorn.
# Dependencies come from the function zip (/var/task) and the deps layer (/opt/python).
export PYTHONPATH="$LAMBDA_TASK_ROOT:/opt/python${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m uvicorn paperqa.serverless.lambda_app:app \
  --host 127.0.0.1 --port "${AWS_LWA_PORT:-8080}" --workers 1 --no-access-log --timeout-keep-alive 75
