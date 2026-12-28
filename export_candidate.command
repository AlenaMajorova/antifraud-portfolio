#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec ./scripts/with_mlflow_python.sh src/export_model.py
