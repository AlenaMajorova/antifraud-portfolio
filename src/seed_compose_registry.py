"""Import the verified project history and version 1 into a fresh Compose registry.

Local-only operation: the CLI targets the separate loopback tracking server
at port 5002. Do not copy or rewrite the original SQLite tracking database.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from log_experiments import ARTIFACTS, PROJECT, build_runs, import_runs
from model_bundle import file_hashes, verify_bundle

TRACKING_URI = "http://127.0.0.1:5002"
NAME = "antifraud_boosters"
VERSION = "1"
EXPERIMENT = "Antifraud / 07 Deployment candidate"
BUNDLE = PROJECT / "deployment/bundle"
REPORT = ARTIFACTS / "deployment/compose_registration.json"


def check_copy(client: MlflowClient, run_id: str, manifest: dict) -> None:
    """Read the mirrored artifact back, and verify bytes before registration."""
    with tempfile.TemporaryDirectory(prefix="antifraud_registry_check_") as tmp:
        model = Path(client.download_artifacts(run_id, "model", dst_path=tmp))
        if file_hashes(model) != manifest["files"]:
            raise RuntimeError("Registry artifact copy differs from the verified bundle")


def candidate_tags(manifest):
    return {"fingerprint": manifest["fingerprint"],
            "original_run_id": manifest["source_run_id"],
            "original_version": VERSION, "origin": "mirrored_verified_bundle"}


def seed_candidate(tracking_uri: str, *, require_proxy: bool = True,
                   bundle: Path = BUNDLE, artifact_location=None) -> dict:
    """Idempotently log a copy of the exported model, not a re-trained model."""
    model_path, manifest = verify_bundle(bundle, NAME, VERSION)
    original = json.loads((ARTIFACTS / "deployment/registration.json").read_text())
    if (manifest["fingerprint"] != original["fingerprint"]
            or manifest["source_run_id"] != original["source_run_id"]):
        raise RuntimeError("Bundle identity differs from the original registry receipt")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    # New store only: never replace or silently re-point an unrelated v1.
    versions = client.search_model_versions(f"name = '{NAME}'")
    if versions:
        if len(versions) != 1:
            raise RuntimeError("Expected the isolated Compose registry to contain exactly one version")
        version = versions[0]
        expected = candidate_tags(manifest)
        if (str(version.version) != VERSION or version.status != "READY"
                or any(version.tags.get(k) != v for k, v in expected.items())
                or version.tags.get("verification") != "passed"):
            raise RuntimeError("Existing registry version is not the verified mirror")
        if require_proxy and not version.source.startswith("mlflow-artifacts:/"):
            raise RuntimeError("Expected an artifact URI served by MLflow's HTTP proxy")
        check_copy(client, version.run_id, manifest)
        client.set_registered_model_alias(NAME, "candidate", VERSION)
        return receipt(version, manifest, tracking_uri)

    existing = client.get_experiment_by_name(EXPERIMENT)
    exp_id = existing.experiment_id if existing else client.create_experiment(
        EXPERIMENT, artifact_location=artifact_location,
        tags={"purpose": "Mirror of the original verified deployment candidate"})
    exp = client.get_experiment(exp_id)
    if require_proxy and not exp.artifact_location.startswith("mlflow-artifacts:/"):
        raise RuntimeError("Compose experiment does not use artifact proxy storage")

    tags = candidate_tags(manifest)
    existing_runs = client.search_runs([exp_id],
        filter_string=f"tags.fingerprint = '{manifest['fingerprint']}'",
        max_results=100)
    finished = [r for r in existing_runs if r.info.status == "FINISHED"
                and all(r.data.tags.get(k) == v for k, v in tags.items())]
    if len(finished) > 1:
        raise RuntimeError("Multiple finished mirror runs found")
    if finished:
        run = finished[0]
    else:
        info = client.create_run(exp_id, tags={**tags,
            "run_kind": "deployment_candidate", "test_previously_inspected": "true"},
            run_name="LightGBM + CatBoost | seed=42 | mirrored").info
        try:
            verification = json.loads((ARTIFACTS / "deployment/verification.json").read_text())
            for key, value in {"seed": 42, "n_features": 432,
                               "lightgbm_weight": 0.5, "catboost_weight": 0.5,
                               "review_rate": 0.01, "input_contract": "prepared_features"}.items():
                client.log_param(info.run_id, key, value)
            for split, result in verification["splits"].items():
                for key, value in result["metrics"].items():
                    client.log_metric(info.run_id, f"{split}_{key}", float(value))
            client.log_metric(info.run_id, "packaged_smoke_test_max_abs_error",
                              float(original["registered_smoke_test_max_abs_error"]))
            client.log_artifact(info.run_id, str(ARTIFACTS / "deployment/verification.json"),
                                "verification")
            client.log_artifact(info.run_id, str(bundle / "manifest.json"), "provenance")
            client.log_artifacts(info.run_id, str(model_path), "model")
            check_copy(client, info.run_id, manifest)
            client.set_terminated(info.run_id, status="FINISHED")
            run = client.get_run(info.run_id)
        except Exception:
            client.set_terminated(info.run_id, status="FAILED")
            raise

    check_copy(client, run.info.run_id, manifest)
    source = run.info.artifact_uri.rstrip("/") + "/model"
    if require_proxy and not source.startswith("mlflow-artifacts:/"):
        raise RuntimeError("Mirror artifacts do not use the MLflow HTTP proxy")
    # Registered version references the new mirror run. The copied MLmodel
    # retains the original run ID as provenance, which is separately tagged.
    # Do not reference the logged-model ID from a different registry.
    try:
        client.create_registered_model(NAME)
    except mlflow.exceptions.MlflowException as e:
        if e.error_code not in ("RESOURCE_ALREADY_EXISTS", "ALREADY_EXISTS"):
            raise
    version = client.create_model_version(NAME, source=source, run_id=run.info.run_id,
        tags={**tags, "verification": "passed"})
    if str(version.version) != VERSION or version.status != "READY":
        raise RuntimeError(f"Expected READY version 1, received {version.version} {version.status}")
    client.update_model_version(NAME, VERSION,
        description="Byte-verified mirror of the original candidate. Fixed seed 42, "
                    "equal-weight LightGBM/CatBoost, prepared features only; retrospective test.")
    client.set_registered_model_alias(NAME, "candidate", VERSION)
    return receipt(version, manifest, tracking_uri)


def receipt(version, manifest, tracking_uri):
    return {"tracking_uri": tracking_uri, "model_name": NAME,
            "model_version": str(version.version), "model_status": version.status,
            "registry_run_id": version.run_id, "original_run_id": manifest["source_run_id"],
            "fingerprint": manifest["fingerprint"], "artifact_uri": version.source,
            "bundle_byte_verification": "passed"}


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    default = client.get_experiment_by_name("Default")
    if default is None or not default.artifact_location.startswith("mlflow-artifacts:/"):
        raise RuntimeError("Expected fresh Compose server with HTTP artifact proxy at port 5002")
    # Refuse a preexisting non-mirror model before writing new history.
    for version in client.search_model_versions(f"name = '{NAME}'"):
        if version.tags.get("origin") != "mirrored_verified_bundle":
            raise RuntimeError("Target registry is not the isolated Compose mirror")
    runs = build_runs()
    for experiment in {run.experiment for run in runs}:
        existing = client.get_experiment_by_name(experiment)
        if existing and not existing.artifact_location.startswith("mlflow-artifacts:/"):
            raise RuntimeError(f"Experiment does not use artifact proxy: {experiment}")
    imported, skipped = import_runs(runs, TRACKING_URI)
    result = seed_candidate(TRACKING_URI)
    result.update(historical_runs_total=len(runs), imported=imported, already_imported=skipped)
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
