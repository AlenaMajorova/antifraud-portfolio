"""Verify the registered version 1 API against saved historical test predictions.

Only loopback addresses are allowed: data never leaves this computer.
For actual HTTP, run in the training environment; for --in-process use the serving runtime.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np
import pandas as pd

from ensemble import signature_dataframe
from verify_ensemble import ARTIFACTS, CONFIG, DATA, CAT_REFERENCE, REFERENCE, TOLERANCE

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
REPORT = Path(os.getenv("API_REPORT", str(ARTIFACTS / "deployment/api_verification.json")))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Unexpected API redirect")


OPENER = build_opener(ProxyHandler({}), NoRedirect())


def fetch(path, body=None):
    address = urlsplit(API_URL)
    if address.scheme != "http" or address.hostname != "127.0.0.1" or address.username or address.password or address.path or address.query or address.fragment:
        raise ValueError("API_URL must be an HTTP loopback URL without a path")
    data = json.dumps(body, allow_nan=False).encode() if body is not None else None
    request = Request(API_URL + path, data=data, headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=180) as response:
        return json.load(response)


def verify(fetch, transport):
    schema = fetch("/schema")
    ready = fetch("/ready")
    assert fetch("/health")["status"] == "ok"
    assert ready["status"] == "ready" and ready["feature_count"] == 432
    assert ready["model_version"] == "1", "Historical reference belongs to version 1"
    config = json.loads(CONFIG.read_text())
    lgb = pd.read_parquet(REFERENCE / "all_test_predictions.parquet",
                          columns=["TransactionID", "LightGBM"]).set_index("TransactionID")
    cat = pd.read_parquet(CAT_REFERENCE).set_index("TransactionID")
    ids = lgb.index[:32].tolist()
    frame = pd.read_parquet(DATA, columns=config["feature_cols"] + ["TransactionID"],
                            filters=[("TransactionID", "in", ids)]).set_index("TransactionID").loc[ids]
    frame = signature_dataframe(frame, config)
    records = frame.astype(object).where(frame.notna(), None).to_dict(orient="records")
    body = {"transactions": [{"transaction_id": int(tid), "features": row}
                             for tid, row in zip(ids, records)]}
    result = fetch("/predict", body)
    assert result["model_name"] == ready["model_name"]
    assert result["model_version"] == ready["model_version"]
    assert [r["transaction_id"] for r in result["predictions"]] == ids
    outputs = ["lightgbm_score", "catboost_score", "risk_score"]
    actual = pd.DataFrame(result["predictions"])[outputs].to_numpy()
    expected = np.column_stack((lgb.loc[ids, "LightGBM"], cat.loc[ids, "score"]))
    expected = np.column_stack((expected, expected.mean(axis=1)))
    np.testing.assert_allclose(actual, expected, atol=TOLERANCE, rtol=0)
    synthetic = fetch("/predict", schema["example_request"])
    # All fields present, but every value missing, is explicitly allowed.
    null_example = {"transactions": [{"transaction_id": 1, "features": {
        f["name"]: None for f in schema["features"]
    }}]}
    null_result = fetch("/predict", null_example)
    assert len(null_result["predictions"]) == 1
    assert len(synthetic["predictions"]) == 1
    report = {"transport": transport, "model_name": ready["model_name"], "model_version": ready["model_version"],
              "model_source": ready.get("model_source", "registry"),
              "feature_count": ready["feature_count"], "historical_test_rows": len(ids),
              "max_abs_error": float(np.max(np.abs(actual - expected))),
              "tolerance": TOLERANCE, "synthetic_example_passed": len(synthetic["predictions"]) == 1,
              "all_null_example_passed": True, "api_health": "ok"}
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-process", action="store_true",
                        help="Use FastAPI TestClient with the actual registered model; no network socket.")
    args = parser.parse_args()
    if not args.in_process:
        verify(fetch, "http")
        return
    from fastapi.testclient import TestClient

    # Explicit local registry unless testing a portable bundle.
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    from src.api import app
    if not os.getenv("MODEL_BUNDLE_PATH"):
        os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{project / 'mlflow_store/mlflow.db'}"
    with TestClient(app) as client:
        def local_fetch(path, body=None):
            response = client.get(path) if body is None else client.post(path, json=body)
            response.raise_for_status()
            return response.json()
        verify(local_fetch, "fastapi_testclient")


if __name__ == "__main__":
    main()
