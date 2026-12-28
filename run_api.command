#!/bin/bash
# Start a single local worker; load the fixed registry version at startup.
set -euo pipefail
cd "$(dirname "$0")"

# Fresh deployments can use their own dedicated serving environment.
if [ -z "${MLFLOW_PYTHON:-}" ] && [ -x .venv-api/bin/python ]; then
    export MLFLOW_PYTHON="$PWD/.venv-api/bin/python"
fi
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5001}"
export MODEL_VERSION="${MODEL_VERSION:-1}"
echo "API docs: http://127.0.0.1:${API_PORT:-8000}/docs"
exec ./scripts/with_mlflow_python.sh -m uvicorn src.api:app --host 127.0.0.1 --port "${API_PORT:-8000}" --workers 1
