#!/bin/bash
# Run a Python command with the local MLflow + booster runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_ENABLE_TELEMETRY=false
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/antifraud_mpl}"
PY="${MLFLOW_PYTHON:-}"
if [ -z "$PY" ]; then
    if [ -x .venv-mlflow/bin/python ] && .venv-mlflow/bin/python -c 'import mlflow' >/dev/null 2>&1; then
        PY="$PWD/.venv-mlflow/bin/python"
    elif [ -f .mlflow-python ]; then
        PY="$(cat .mlflow-python)"
    else
        echo "Prepare MLflow first: ./run_mlflow.command --import-only" >&2
        exit 1
    fi
fi
"$PY" -c 'import mlflow; assert mlflow.__version__ == "3.16.1"; import catboost, pyarrow, sklearn; assert catboost.__version__ == "1.2.10"'
# This Mac's existing MLflow environment has CatBoost but lacks LightGBM.
# LightGBM's installed wheel is py3-none-macosx_arm64: its Python code and
# architecture-specific native library can be read via a temporary overlay.
# Do not modify either previously prepared environment.
if ! "$PY" -c 'import lightgbm; assert lightgbm.__version__ == "4.6.0"' >/dev/null 2>&1; then
    if [ ! -x .venv/bin/python ]; then
        echo "Install lightgbm==4.6.0 in the chosen MLflow environment, or prepare the training .venv." >&2
        exit 1
    fi
    LGB_DIR="$(.venv/bin/python -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("lightgbm").origin).parent)')"
    LGB_META="$(dirname "$LGB_DIR")/lightgbm-4.6.0.dist-info"
    if [ ! -f "$LGB_META/WHEEL" ] || ! grep -q '^Tag: py3-none-' "$LGB_META/WHEEL"; then
        echo "Install lightgbm==4.6.0 in the selected MLflow interpreter; no compatible local wheel overlay." >&2
        exit 1
    fi
    OVERLAY="$(mktemp -d "${TMPDIR:-/tmp}/antifraud_mlflow_lgb.XXXXXX")"
    trap 'rm -rf -- "$OVERLAY"' EXIT
    ln -s "$LGB_DIR" "$OVERLAY/lightgbm"
    ln -s "$LGB_META" "$OVERLAY/lightgbm-4.6.0.dist-info"
    export PYTHONPATH="$OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
    "$PY" -c 'import lightgbm; assert lightgbm.__version__ == "4.6.0"'
fi
"$PY" "$@"
