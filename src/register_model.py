"""Package and register the verified fixed-seed candidate in local MLflow."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types.schema import ColSpec, Schema

from ensemble import signature_dataframe
from verify_ensemble import (ARTIFACTS, CAT, CAT_REFERENCE, CONFIG, DATA, LGB, PROJECT,
                             REFERENCE, REPORT, TOLERANCE, sha256)

EXPERIMENT = "Antifraud / 07 Deployment candidate"
MODEL_NAME = "antifraud_boosters"
ALIAS = "candidate"
SOURCE_CODE = PROJECT / "src/mlflow_model.py"
CORE = PROJECT / "src/ensemble.py"
REQUIREMENTS = [
    "mlflow==3.16.1", "lightgbm==4.6.0", "catboost==1.2.10",
    "pandas==2.3.3", "numpy==2.2.6", "scipy==1.17.1",
    "cloudpickle==3.1.2",
]


def checked_report():
    if not REPORT.is_file():
        raise RuntimeError("Run src/verify_ensemble.py before registration")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    for path in (CONFIG, LGB, CAT):
        if report["model_files"].get(str(path.relative_to(ARTIFACTS))) != sha256(path):
            raise RuntimeError(f"Candidate weights/config changed: {path.name}; verify again")
    if report["implementation_sha256"] != sha256(CORE):
        raise RuntimeError("Inference implementation changed; verify again")
    if set(report["splits"]) != {"val", "test"} or not all(
        r["identical_review_queue"] and max(r["max_abs_error"].values()) <= TOLERANCE
        for r in report["splits"].values()
    ):
        raise RuntimeError("Prediction parity verification failed")
    return report


def make_signature(config):
    fields = []
    for col in config["feature_cols"]:
        levels = config["lightgbm"]["categories"].get(col)
        kind = "string" if levels and isinstance(levels[0], str) else "double"
        fields.append(ColSpec(kind, col, required=True))
    return ModelSignature(Schema(fields), Schema([
        ColSpec("double", "lightgbm_score"),
        ColSpec("double", "catboost_score"),
        ColSpec("double", "risk_score"),
    ]))


def example(config):
    # Synthetic feature row: no individual real transaction is logged.
    row = {}
    for col in config["feature_cols"]:
        levels = config["lightgbm"]["categories"].get(col)
        row[col] = "__EXAMPLE__" if levels and isinstance(levels[0], str) else 0.0
    return signature_dataframe(pd.DataFrame([row]), config)


def smoke_test(uri, config):
    model = mlflow.pyfunc.load_model(uri)
    lgb = pd.read_parquet(REFERENCE / "all_test_predictions.parquet",
                          columns=["TransactionID", "LightGBM"]).set_index("TransactionID")
    cat = pd.read_parquet(CAT_REFERENCE).set_index("TransactionID")
    ids = lgb.index[:32].tolist()
    frame = pd.read_parquet(DATA, columns=config["feature_cols"] + ["TransactionID"],
                            filters=[("TransactionID", "in", ids)]).set_index("TransactionID").loc[ids]
    inputs = signature_dataframe(frame, config)
    expected = np.column_stack((lgb.loc[ids, "LightGBM"], cat.loc[ids, "score"]))
    expected = np.column_stack((expected, expected.mean(axis=1)))
    prediction = model.predict(inputs)
    if list(prediction.columns) != ["lightgbm_score", "catboost_score", "risk_score"]:
        raise AssertionError("Unexpected output schema")
    np.testing.assert_allclose(prediction.to_numpy(), expected, atol=TOLERANCE, rtol=0)
    error = float(np.max(np.abs(prediction.to_numpy() - expected)))
    print(f"Packaged pyfunc smoke test (32 historical test rows), max abs error: {error}", flush=True)
    return error


def verify_alias(client, version, config, fingerprint):
    """Confirm name/alias resolution and save a small registration receipt."""
    resolved = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    if resolved.version != version.version or resolved.tags.get("fingerprint") != fingerprint:
        raise RuntimeError("Candidate alias points to an unexpected model version")
    alias_uri = f"models:/{MODEL_NAME}@{ALIAS}"
    error = smoke_test(alias_uri, config)
    receipt = {"registered_model": MODEL_NAME, "version": str(version.version),
               "alias": ALIAS, "uri": alias_uri, "fingerprint": fingerprint,
               "source_run_id": version.run_id, "model_status": resolved.status,
               "registered_smoke_test_rows": 32, "registered_smoke_test_max_abs_error": error,
               "component_sources": {
                    "lightgbm": str(LGB.relative_to(ARTIFACTS)),
                    "catboost": str(CAT.relative_to(ARTIFACTS)),
                    "preprocessing": str(CONFIG.relative_to(ARTIFACTS)),
               }}
    path = ARTIFACTS / "deployment/registration.json"
    path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Verified alias: {alias_uri}, version {resolved.version}", flush=True)


def main():
    report = checked_report()
    fingerprint = hashlib.sha256(json.dumps({
        "weights_and_config": report["model_files"], "core": sha256(CORE),
        "adapter": sha256(SOURCE_CODE), "requirements": REQUIREMENTS,
        "seed": 42, "weights": report["weights"],
    }, sort_keys=True).encode()).hexdigest()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    store = PROJECT / "mlflow_store"
    uri = f"sqlite:///{store / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    for version in versions:
        if version.tags.get("fingerprint") == fingerprint and version.status == "READY":
            uri = f"models:/{MODEL_NAME}/{version.version}"
            smoke_test(uri, config)
            client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
            verify_alias(client, version, config, fingerprint)
            print(f"Already registered: {uri}; alias {ALIAS}", flush=True)
            return

    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        exp_id = client.create_experiment(
            EXPERIMENT, artifact_location=(store / "artifacts/07_Deployment_candidate").as_uri(),
            tags={"purpose": "Verified deployment candidate; no training on the inspected test"})
    else:
        exp_id = exp.experiment_id
    with mlflow.start_run(experiment_id=exp_id, run_name="LightGBM + CatBoost | seed=42 | verified",
                          tags={"origin": "verified_saved_weights", "fingerprint": fingerprint,
                                "run_kind": "deployment_candidate",
                                "test_previously_inspected": "true"}):
        mlflow.log_params({"seed": 42, "n_features": len(config["feature_cols"]),
                           "lightgbm_weight": report["weights"]["lightgbm_weight"],
                           "catboost_weight": report["weights"]["catboost_weight"],
                           "review_rate": 0.01, "input_contract": "prepared_features"})
        for split, result in report["splits"].items():
            mlflow.log_metrics({f"{split}_{k}": float(v) for k, v in result["metrics"].items()})
        mlflow.log_artifact(str(REPORT), artifact_path="verification")
        info = mlflow.pyfunc.log_model(
            name="antifraud_ensemble",
            python_model=str(SOURCE_CODE),
            code_paths=[str(CORE)],
            artifacts={"config": str(CONFIG), "lightgbm": str(LGB), "catboost": str(CAT)},
            signature=make_signature(config),
            input_example=example(config),
            pip_requirements=REQUIREMENTS,
            metadata={"fingerprint": fingerprint, "seed": 42, "verified": True,
                      "input_contract": "432 prepared IEEE-CIS features",
                      "score_type": "risk score; not calibrated probability"},
        )
        print(f"Logged pyfunc model: {info.model_uri}", flush=True)
        error = smoke_test(info.model_uri, config)
        mlflow.log_metric("packaged_smoke_test_max_abs_error", error)
        version = mlflow.register_model(info.model_uri, MODEL_NAME, tags={
            "fingerprint": fingerprint, "seed": "42", "verification": "passed",
            "selection": "fixed seeded deployment candidate; retrospective test",
        })
        client.update_model_version(MODEL_NAME, version.version,
            description="Fixed seed 42: original LightGBM + repeated CPU CatBoost. "
                        "Equal-weight risk score. Verified against all saved validation/test scores. "
                        "Prepared features only; not a production-approved model.")
        # Only attach the candidate alias after successful scoring by registry URI.
        smoke_test(f"models:/{MODEL_NAME}/{version.version}", config)
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
        verify_alias(client, version, config, fingerprint)
        print(f"Registered: models:/{MODEL_NAME}/{version.version}; alias {ALIAS}", flush=True)


if __name__ == "__main__":
    main()
