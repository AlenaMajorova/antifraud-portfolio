"""Replay only the published aggregate experiment history into local MLflow."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "results/public_history.json"
STORE = ROOT / "mlflow_store"


def load_history(path: Path = HISTORY) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = data["runs"]
    if data["format_version"] != 1 or len(runs) != data["run_count"]:
        raise ValueError("Invalid history format")
    names = set()
    for run in runs:
        if set(run) != {"experiment", "name", "params", "metrics", "tags", "history"}:
            raise ValueError("Unexpected public run fields")
        identity = (run["experiment"], run["name"])
        if identity in names:
            raise ValueError("Duplicate experiment/run")
        names.add(identity)
        if not all(math.isfinite(v) for v in run["metrics"].values()):
            raise ValueError("Non-finite aggregate metric")
        for key, value, step in run["history"]:
            if not key.startswith("history_") or not math.isfinite(value) or not isinstance(step, int):
                raise ValueError("Invalid history point")
    return runs


def import_history(runs: list[dict], tracking_uri: str, artifact_root: Path | None = None):
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param

    client = MlflowClient(tracking_uri=tracking_uri)
    experiments = {}
    imported = skipped = 0
    for run in runs:
        name = run["experiment"]
        if name not in experiments:
            existing = client.get_experiment_by_name(name)
            location = None
            if artifact_root is not None:
                location = (artifact_root / name.split(" / ")[-1].replace(" ", "_")).resolve().as_uri()
            experiments[name] = (existing.experiment_id if existing else
                                 client.create_experiment(name, artifact_location=location))
        exp = experiments[name]
        digest = hashlib.sha256(json.dumps(run, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        existing_runs = client.search_runs([exp], filter_string=f"tags.public_import_id = '{digest}'", max_results=100)
        if any(r.info.status == "FINISHED" for r in existing_runs):
            skipped += 1
            continue
        record = client.create_run(exp, run_name=run["name"], tags={**run["tags"], "public_import_id": digest})
        run_id = record.info.run_id
        now = int(time.time() * 1000)
        try:
            client.log_batch(run_id, params=[Param(k, str(v)) for k,v in run["params"].items()],
                             metrics=[Metric(k, v, now, 0) for k,v in run["metrics"].items()], synchronous=True)
            values = [Metric(k, v, now, step) for k,v,step in run["history"]]
            for start in range(0, len(values), 500):
                client.log_batch(run_id, metrics=values[start:start+500], synchronous=True)
            client.set_terminated(run_id, status="FINISHED")
            imported += 1
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
    return imported, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tracking-uri", default=None, help="Override local SQLite store")
    args = parser.parse_args()
    runs = load_history()
    print(f"Validated {len(runs)} saved aggregate runs across {len({r['experiment'] for r in runs})} experiments.")
    if args.dry_run:
        return
    STORE.mkdir(exist_ok=True)
    uri = args.tracking_uri or f"sqlite:///{STORE / 'mlflow.db'}"
    artifact_root = None if args.tracking_uri else STORE / "artifacts"
    if artifact_root:
        artifact_root.mkdir(exist_ok=True)
    a,b = import_history(runs, uri, artifact_root)
    print(f"Imported: {a}; already imported: {b}; no training performed.")


if __name__ == "__main__":
    main()
