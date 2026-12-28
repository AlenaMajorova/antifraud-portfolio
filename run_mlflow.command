#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [ "${1:-}" = "--dry-run" ]; then
    exec python3.11 src/log_experiments.py --dry-run
fi

export PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_ENABLE_TELEMETRY=false
VENV=".venv-mlflow"
PY="$PWD/$VENV/bin/python"
valid_mlflow() {
    [ -x "$1" ] && "$1" -c 'import mlflow; assert mlflow.__version__ == "3.16.1"' >/dev/null 2>&1
}

# Optional existing interpreter, configured locally and never modified.
if [ -n "${MLFLOW_PYTHON:-}" ]; then
    PY="$MLFLOW_PYTHON"
    if ! valid_mlflow "$PY"; then
        echo "MLFLOW_PYTHON must point to an interpreter with MLflow 3.16.1." >&2
        exit 1
    fi
elif ! valid_mlflow "$PY"; then
    if [ -f .mlflow-python ]; then
        EXISTING="$(cat .mlflow-python)"
        if valid_mlflow "$EXISTING"; then
            PY="$EXISTING"
            echo "Использую существующее окружение MLflow (без изменений)."
        fi
    fi
    if ! valid_mlflow "$PY"; then
        PY="$PWD/$VENV/bin/python"
        if [ ! -x "$PY" ]; then
            python3.11 -m venv "$VENV"
        fi
        echo "Устанавливаю MLflow в отдельное окружение $VENV…"
        if command -v uv >/dev/null 2>&1; then
            uv pip install --python "$PY" -r requirements-mlflow.txt
        else
            "$PY" -m ensurepip --upgrade
            "$PY" -m pip install -r requirements-mlflow.txt
        fi
    fi
fi

# Always import into the local store, even if a different tracking URI is set.
unset MLFLOW_TRACKING_URI
"$PY" src/log_experiments.py
if [ "${1:-}" = "--import-only" ]; then
    exit 0
fi

export PATH="$(dirname "$PY"):$PATH"
echo "MLflow UI: http://127.0.0.1:${MLFLOW_PORT:-5001}"
exec "$PY" -m mlflow server \
    --backend-store-uri "sqlite:///$PWD/mlflow_store/mlflow.db" \
    --default-artifact-root "$PWD/mlflow_store/artifacts" \
    --no-serve-artifacts --host 127.0.0.1 --port "${MLFLOW_PORT:-5001}"
