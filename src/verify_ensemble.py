"""Verify the frozen, seed-42 deployment candidate against historical predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss

from ensemble import FraudEnsemble, select_review_queue

PROJECT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT / "artifacts"
CONFIG = ARTIFACTS / "02-tabular_baseline/baseline_config.json"
LGB = ARTIFACTS / "02-tabular_baseline/lightgbm.txt"
CAT = ARTIFACTS / "publication/repeats/cat_42.cbm"
DATA = ARTIFACTS / "01-eda/transactions.parquet"
REFERENCE = ARTIFACTS / "повторная_оценка/тест"
CAT_REFERENCE = ARTIFACTS / "publication/repeats/cat_42.parquet"
REPORT = ARTIFACTS / "deployment/verification.json"
TOLERANCE = 2e-5


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(y, ids, scores):
    chosen = select_review_queue(ids, scores)
    hits = int(y[chosen].sum())
    return {"average_precision": float(average_precision_score(y, scores)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "log_loss": float(log_loss(y, scores)),
            "review_count": len(chosen), "fraud_detected": hits,
            "false_positives": len(chosen) - hits, "precision_at_1pct": hits / len(chosen),
            "recall_at_1pct": hits / y.sum()}


def verify(threads=4, batch_size=8192):
    model = FraudEnsemble(CONFIG, LGB, CAT, threads=threads)
    report = {"candidate": "LightGBM + CatBoost (seed 42, repeat series)",
              "seed": 42, "weights": model.weights, "tolerance": TOLERANCE,
              "test_previously_inspected": True,
              "model_files": {str(p.relative_to(ARTIFACTS)): sha256(p) for p in (CONFIG, LGB, CAT)},
              "implementation_sha256": sha256(PROJECT / "src/ensemble.py"),
              "splits": {}}
    cat_ref = pd.read_parquet(CAT_REFERENCE).set_index("TransactionID", verify_integrity=True)
    expected = pd.read_csv(ARTIFACTS / "publication/tables/seed_metrics.csv")
    expected = expected[(expected.model == "Два бустинга") & (expected.seed == 42)]
    for split, filename, period in [("val", "all_validation_predictions.parquet", "Валидация"),
                                    ("test", "all_test_predictions.parquet", "Тест")]:
        source = pd.read_parquet(DATA, columns=model.features + ["TransactionID", "isFraud"],
                                 filters=[("split", "==", split)])
        ids, y = source.TransactionID.to_numpy(), source.isFraud.to_numpy()
        ref = pd.read_parquet(REFERENCE / filename, columns=["TransactionID", "isFraud", "LightGBM"])
        ref = ref.set_index("TransactionID", verify_integrity=True).reindex(ids)
        if not np.array_equal(ref.isFraud.to_numpy(), y):
            raise ValueError(f"Reference IDs or labels differ: {split}")
        a, b = ref.LightGBM.to_numpy(), cat_ref.reindex(ids).score.to_numpy()
        reference_scores = np.column_stack((a, b, 0.5 * a + 0.5 * b))
        if not np.isfinite(reference_scores).all():
            raise ValueError(f"Missing scores in {split} reference")
        batches = []
        for start in range(0, len(source), batch_size):
            out = model.predict(source.iloc[start:start + batch_size][model.features])
            batches.append(out.to_numpy())
            if start == 0 or (start // batch_size + 1) % 5 == 0:
                print(f"{split}: {min(start+batch_size, len(source))}/{len(source)}", flush=True)
        actual = np.concatenate(batches)
        delta = np.abs(actual - reference_scores).max(axis=0)
        if np.any(delta > TOLERANCE):
            raise AssertionError(f"{split}: score mismatch, max abs error {delta}")
        actual_queue = select_review_queue(ids, actual[:, 2])
        ref_queue = select_review_queue(ids, reference_scores[:, 2])
        if not np.array_equal(ids[actual_queue], ids[ref_queue]):
            raise AssertionError(f"{split}: different review queue")
        result = metrics(y, ids, actual[:, 2])
        exp = expected[expected.period == period].iloc[0]
        assert result["fraud_detected"] == int(exp.hits) and result["review_count"] == int(exp.reviews)
        assert abs(result["average_precision"] - float(exp.ap)) <= TOLERANCE
        report["splits"][split] = {"n": len(ids), "metrics": result,
                                   "max_abs_error": dict(zip(["lightgbm", "catboost", "ensemble"], delta.tolist())),
                                   "identical_review_queue": True}
        print(split, result, "max abs error:", delta, flush=True)
        del source, batches, actual
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    report = verify(args.threads, args.batch_size)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Verification passed: {REPORT}", flush=True)


if __name__ == "__main__":
    main()
