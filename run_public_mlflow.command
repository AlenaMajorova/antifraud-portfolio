#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${MLFLOW_PYTHON:-$PWD/.venv-mlflow/bin/python}"
if [ ! -x "$PY" ]; then
    echo "Create .venv-mlflow and install requirements-mlflow.txt first (see README)." >&2
    exit 1
fi
export MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_ENABLE_TELEMETRY=false PYTHONDONTWRITEBYTECODE=1
unset MLFLOW_TRACKING_URI
"$PY" src/import_public_history.py
echo "MLflow UI: http://127.0.0.1:${MLFLOW_PORT:-5003}"
exec "$PY" -m mlflow server \
    --backend-store-uri "sqlite:///$PWD/mlflow_store/mlflow.db" \
    --default-artifact-root "$PWD/mlflow_store/artifacts" \
    --no-serve-artifacts --host 127.0.0.1 --port "${MLFLOW_PORT:-5003}"
