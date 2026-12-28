#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
if [ ! -x .venv/bin/python ]; then
    echo "Создаю локальное окружение проекта с Python 3.11"
    python3.11 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
fi
export PATH="$PWD/.venv/bin:$PATH"
exec .venv/bin/python -u src/resume.py "$@"
