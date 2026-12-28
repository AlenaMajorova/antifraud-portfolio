"""Export the verified registry candidate without retraining or downloading data."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import mlflow

from model_bundle import file_hashes, verify_bundle

PROJECT = Path(__file__).resolve().parents[1]
DEST = PROJECT / "deployment/bundle"
RECEIPT = PROJECT / "artifacts/deployment/registration.json"
NAME = "antifraud_boosters"
VERSION = "1"


def main():
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    if receipt["registered_model"] != NAME or receipt["version"] != VERSION:
        raise RuntimeError("Expected the verified registration receipt for candidate version 1")
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT / 'mlflow_store/mlflow.db'}")
    uri = f"models:/{NAME}/{VERSION}"
    info = mlflow.MlflowClient().get_model_version(NAME, VERSION)
    if (info.status != "READY" or info.tags.get("verification") != "passed"
            or info.tags.get("fingerprint") != receipt["fingerprint"]
            or info.run_id != receipt["source_run_id"]):
        raise RuntimeError("Registry version does not match the verified registration receipt")

    if DEST.exists():
        _, manifest = verify_bundle(DEST, NAME, VERSION)
        if (manifest["fingerprint"] != receipt["fingerprint"]
                or manifest["source_run_id"] != receipt["source_run_id"]):
            raise RuntimeError("Existing bundle differs from the verified receipt; leave it intact")
        print(f"Already exported and verified: {DEST}", flush=True)
        return

    DEST.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=DEST.parent) as temp:
        root = Path(temp)
        staging = root / "bundle"
        staging.mkdir()
        download_dir = root / "download"
        download_dir.mkdir()
        source = Path(mlflow.artifacts.download_artifacts(
            artifact_uri=uri, dst_path=str(download_dir)))
        # Copy the actual self-contained MLflow artifact; do not rebuild weights.
        # Do not include Python caches created during local inference.
        shutil.copytree(source, staging / "model", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        hashes = file_hashes(staging / "model")
        manifest = {
            "format_version": 1, "model_name": NAME, "model_version": VERSION,
            "source_uri": uri, "source_run_id": info.run_id,
            "fingerprint": receipt["fingerprint"], "files": hashes,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        verify_bundle(staging, NAME, VERSION)
        # Never overwrite an existing export in a normal rerun.
        if DEST.exists():
            raise RuntimeError("Bundle already exists; refusing to overwrite it")
        os.rename(staging, DEST)
        print(f"Exported {len(hashes)} files from {uri} to {DEST}", flush=True)


if __name__ == "__main__":
    main()
