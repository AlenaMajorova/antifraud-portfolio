"""HTTP inference boundary for the registered, prepared-feature antifraud model."""
from __future__ import annotations

import logging
import math
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Callable
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.model_bundle import verify_bundle

LOGGER = logging.getLogger(__name__)
MODEL_NAME = "antifraud_boosters"
SCORE_COLUMNS = ["lightgbm_score", "catboost_score", "risk_score"]
MAX_BATCH = 256
MAX_NUMERIC = float(np.finfo(np.float32).max)


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    transaction_id: int = Field(ge=1, le=2**53 - 1)
    features: dict[str, str | int | float | None]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    transactions: list[Transaction] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    transaction_id: int
    lightgbm_score: float = Field(ge=0, le=1)
    catboost_score: float = Field(ge=0, le=1)
    risk_score: float = Field(ge=0, le=1)


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    predictions: list[Prediction]


@dataclass
class Runtime:
    model: object
    version: str
    schema: dict[str, str]
    integer_fields: frozenset[str] = frozenset()
    source: str = "registry"
    # One model instance with native libraries; serialize scoring per process.
    lock: threading.Lock = field(default_factory=threading.Lock)


def load_runtime() -> Runtime:
    """Load once at process startup and keep the concrete version in memory."""
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
    version = os.getenv("MODEL_VERSION", "1")
    if not version.isascii() or not version.isdecimal() or int(version) < 1:
        raise RuntimeError("MODEL_VERSION must be a positive numeric registry version")

    bundle_root = os.getenv("MODEL_BUNDLE_PATH")
    if bundle_root:
        # An immutable local export of the registered model. No tracking server
        # or original Mac artifact path is needed at inference time.
        model_path, manifest = verify_bundle(Path(bundle_root), MODEL_NAME, version)
        loaded = mlflow.pyfunc.load_model(str(model_path.resolve()))
        if (loaded.metadata.metadata or {}).get("fingerprint") != manifest["fingerprint"]:
            raise RuntimeError("Model fingerprint differs from export manifest")
        if loaded.metadata.run_id != manifest["source_run_id"]:
            raise RuntimeError("Model source run differs from export manifest")
        version = manifest["model_version"]
        source = "bundle"
    else:
        mlflow.set_tracking_uri(uri)
        client = mlflow.MlflowClient()
        version_info = client.get_model_version(MODEL_NAME, version)
        if version_info.status != "READY":
            raise RuntimeError(f"Registry version {version} is not READY")
        loaded = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version_info.version}")
        if (version_info.tags.get("verification") != "passed"
                or not version_info.tags.get("fingerprint")
                or (loaded.metadata.metadata or {}).get("fingerprint") != version_info.tags["fingerprint"]):
            raise RuntimeError("Registry model fingerprint or verification status is invalid")
        original_run_id = version_info.tags.get("original_run_id", version_info.run_id)
        if loaded.metadata.run_id != original_run_id:
            raise RuntimeError("Registry model source run differs from its provenance")
        version = str(version_info.version)
        source = "registry"
    input_schema = loaded.metadata.get_input_schema()
    output_schema = loaded.metadata.get_output_schema()
    if input_schema is None or output_schema is None:
        raise RuntimeError("The registered model must have input and output signatures")
    schema = {col.name: col.type.name for col in input_schema.inputs}
    if (len(schema) != 432 or set(schema.values()) != {"string", "double"}
            or not all(col.required for col in input_schema.inputs)):
        raise RuntimeError("Unsupported model input signature")
    if [(col.name, col.type.name) for col in output_schema.inputs] != [
        (name, "double") for name in SCORE_COLUMNS
    ]:
        raise RuntimeError("Unsupported model output signature")

    # The signature describes numeric categories as double for nullable input.
    # Read the packaged ensemble's vocabulary to enforce integral identifiers.
    # No access to training tables or a separate mutable configuration is needed.
    core = loaded.unwrap_python_model().ensemble
    integer_fields = frozenset(name for name, levels in core.categories.items()
                               if levels and type(levels[0]) is int)
    if set(core.features) != set(schema):
        raise RuntimeError("Packaged feature names differ from model signature")
    runtime = Runtime(loaded, version, schema, integer_fields, source)
    # Do not declare readiness until the model actually produces valid scores.
    score(runtime, to_frame(example_request(runtime), runtime))
    LOGGER.info("Loaded %s version %s from %s (%s features)", MODEL_NAME, runtime.version, source, len(schema))
    return runtime


def example_request(runtime: Runtime) -> PredictRequest:
    """A complete synthetic request, safe to use in documentation and demos."""
    features = {name: "__EXAMPLE__" if dtype == "string" else 0.0
                for name, dtype in runtime.schema.items()}
    return PredictRequest(transactions=[Transaction(transaction_id=1, features=features)])


def to_frame(body: PredictRequest, runtime: Runtime) -> pd.DataFrame:
    ids = [row.transaction_id for row in body.transactions]
    if len(set(ids)) != len(ids):
        raise HTTPException(422, detail="transaction_id must be unique within a request")

    names = set(runtime.schema)
    for row in body.transactions:
        missing, extra = names - set(row.features), set(row.features) - names
        if missing or extra:
            # Report field names, never feature values or transaction payloads.
            raise HTTPException(422, detail={
                "message": "Feature schema mismatch",
                "missing_count": len(missing), "extra_count": len(extra),
                "missing": sorted(missing)[:20], "extra": sorted(extra)[:20],
            })
        for name, dtype in runtime.schema.items():
            value = row.features[name]
            if value is None:
                continue
            if dtype == "string":
                if not isinstance(value, str):
                    raise HTTPException(422, detail=f"{name} must be a string or null")
            else:
                if type(value) not in (int, float):
                    raise HTTPException(422, detail=f"{name} must be a number or null")
                try:
                    numeric = float(value)
                except OverflowError:
                    raise HTTPException(422, detail=f"{name} is outside the numeric range") from None
                if not math.isfinite(numeric) or abs(numeric) > MAX_NUMERIC:
                    raise HTTPException(422, detail=f"{name} must be finite and within float32 range")
                if name in runtime.integer_fields and (
                    not numeric.is_integer() or abs(numeric) > 2**53 - 1
                ):
                    raise HTTPException(422, detail=f"{name} must be a safe integer or null")

    rows = [row.features for row in body.transactions]
    # Explicit dtypes matter for batches whose entire column is null.
    return pd.DataFrame({
        name: pd.Series([row[name] for row in rows],
                        dtype=object if dtype == "string" else "float64")
        for name, dtype in runtime.schema.items()
    })


def score(runtime: Runtime, frame: pd.DataFrame) -> pd.DataFrame:
    with runtime.lock:
        scores = runtime.model.predict(frame)
    if (not isinstance(scores, pd.DataFrame)
            or list(scores.columns) != SCORE_COLUMNS or len(scores) != len(frame)):
        raise RuntimeError("Unexpected inference output schema")
    values = scores.to_numpy(dtype="float64")
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise RuntimeError("Model returned invalid scores")
    return scores


def create_app(loader: Callable[[], Runtime] = load_runtime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = loader()
        try:
            yield
        finally:
            app.state.runtime = None

    app = FastAPI(title="Antifraud inference API", version="1.0.0", lifespan=lifespan,
                  description="Scores prepared IEEE-CIS features; does not block or approve transactions.")

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        # FastAPI's default validation body may echo input feature values.
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": error["loc"], "type": error["type"]}
            for error in exc.errors()
        ]})

    def runtime_for(request: Request) -> Runtime:
        runtime = getattr(request.app.state, "runtime", None)
        if runtime is None:
            raise HTTPException(503, detail="Model is not loaded")
        return runtime

    @app.get("/demo", include_in_schema=False)
    def demo():
        """Offline-friendly demonstration; no CDN or external scripts."""
        return FileResponse(Path(__file__).with_name("demo.html"), media_type="text/html")

    @app.get("/health")
    def health():
        """Liveness: the API process responds."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request):
        """Readiness: model was loaded and successfully smoke-tested."""
        runtime = runtime_for(request)
        return {"status": "ready", "model_name": MODEL_NAME,
                "model_version": runtime.version, "model_source": runtime.source,
                "feature_count": len(runtime.schema)}

    @app.get("/schema")
    def schema(request: Request):
        runtime = runtime_for(request)
        return {
            "model_name": MODEL_NAME, "model_version": runtime.version,
            "model_source": runtime.source, "input_type": "prepared_features", "max_batch_size": MAX_BATCH,
            "features": [
                {"name": name, "type": dtype, "required": True, "nullable": True,
                 **({"integer_only": True} if name in runtime.integer_fields else {})}
                for name, dtype in runtime.schema.items()
            ],
            "example_request": example_request(runtime).model_dump(),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request):
        runtime = runtime_for(request)
        frame = to_frame(body, runtime)
        try:
            scores = score(runtime, frame)
        except Exception:
            # Do not send feature values, model internals or stack traces to callers.
            # Avoid logging third-party exception messages containing input values.
            LOGGER.error("Inference failed for model %s version %s", MODEL_NAME, runtime.version)
            raise HTTPException(500, detail="Inference failed") from None
        predictions = [
            Prediction(transaction_id=row.transaction_id, **scores.iloc[i].to_dict())
            for i, row in enumerate(body.transactions)
        ]
        return PredictResponse(model_name=MODEL_NAME, model_version=runtime.version,
                               predictions=predictions)

    return app


app = create_app()
