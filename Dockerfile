# A CPU-only Linux serving image. Native arm64 on Apple Silicon by default.
FROM python:3.11-slim-bookworm AS serving_runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_ENABLE_TELEMETRY=false \
    MODEL_BUNDLE_PATH=/app/deployment/bundle \
    MODEL_VERSION=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# Native OpenMP runtime required by CPU boosters.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin serving

WORKDIR /app
# Reuse the dependency layer when code or model artifacts change.
COPY requirements-api.txt .
RUN python -m pip install -r requirements-api.txt \
    && python -m pip check

COPY src/api.py src/model_bundle.py src/demo.html ./src/
RUN chmod -R a+rX /app

USER serving
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "from urllib.request import urlopen; assert urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200"

CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# Compose uses this image: the verified model is fetched from Registry over HTTP.
FROM serving_runtime AS registry
ENV MODEL_BUNDLE_PATH=""

# Keep the standalone build as the default last stage ("docker build ...").
FROM serving_runtime AS bundled
USER root
COPY deployment/bundle ./deployment/bundle
RUN chmod -R a+rX /app/deployment/bundle
USER serving
