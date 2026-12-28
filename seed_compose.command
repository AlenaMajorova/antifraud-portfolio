#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec ./scripts/with_mlflow_python.sh src/seed_compose_registry.py
