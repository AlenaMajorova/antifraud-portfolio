"""Import historical IEEE-CIS results into MLflow without training any models.

One run represents a saved model/configuration (and seed, when available).
Validation, test and test subperiods have distinct metric prefixes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT / "artifacts"
STORE = PROJECT / "mlflow_store"
EXPERIMENT_PREFIX = "Antifraud / "
PERIODS = {"Валидация": "val", "Тест": "test", "Тест 1": "test_1",
           "Тест 2": "test_2", "Тест 3": "test_3"}
METRICS = {
    "roc_auc": ("roc_auc", "ROC-AUC"),
    "average_precision": ("average_precision", "Average Precision", "ap"),
    "log_loss": ("log_loss", "Log Loss"),
    "brier_score": ("brier_score",),
    "precision_at_1pct": ("precision_at_1pct", "Precision@1%", "precision"),
    "recall_at_1pct": ("recall_at_1pct", "Recall@1%", "recall"),
    "lift_at_1pct": ("lift_at_1pct",),
    "review_count": ("review_count", "Review Count", "reviews"),
    "fraud_detected": ("fraud_detected", "Detected Fraud", "Detected Fraud@1%", "hits"),
    "false_positives": ("false_positives", "False Positives"),
    "n_transactions": ("n",),
    "n_fraud": ("fraud",),
    "risk_threshold": ("threshold",),
    "ties_at_threshold": ("ties",),
    "training_time_sec": ("training_time_sec", "Training Time"),
}
SUMMARY_METRICS = {
    "average_precision_mean": "ap_mean",
    "average_precision_sd": "ap_sd",
    "average_precision_min": "ap_min",
    "average_precision_max": "ap_max",
    "fraud_detected_mean": "hits_mean",
    "fraud_detected_sd": "hits_sd",
    "fraud_detected_min": "hits_min",
    "fraud_detected_max": "hits_max",
    "roc_auc_mean": "auc",
    "precision_at_1pct_mean": "precision",
    "recall_at_1pct_mean": "recall",
}
HISTORY_METRICS = {
    "loss": "train_loss", "train_loss": "train_loss", "val_loss": "val_loss",
    "val_average_precision": "val_average_precision", "val_ap": "val_average_precision",
    "inner_val_ap": "inner_val_average_precision", "inner_ap": "inner_val_average_precision",
    "validation_prauc": "val_prauc_catboost",
    "validation_metric": "validation_metric", "epoch_time_sec": "epoch_time_sec",
    "lr": "learning_rate", "learning_rate": "learning_rate",
}


def rows(root: Path, source: str) -> list[dict[str, str]]:
    with (root / source).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def config(root: Path, source: str) -> dict:
    return json.loads((root / source).read_text(encoding="utf-8"))


def number(value) -> float | None:
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def first(row: dict, names: tuple[str, ...]):
    return next((row[n] for n in names if n in row and row[n] not in ("", None)), None)


def metrics_for(row: dict, split: str) -> dict[str, float]:
    values = {}
    for name, aliases in METRICS.items():
        value = number(first(row, aliases))
        if value is not None:
            values[name] = value
    # Stage 09 omits the review count. Derive only exact counts supported by the CSV.
    if "review_count" not in values and {"fraud_detected", "false_positives"} <= values.keys():
        values["review_count"] = values["fraud_detected"] + values["false_positives"]
    if {"review_count", "precision_at_1pct"} <= values.keys():
        k = values["review_count"]
        hits = k * values["precision_at_1pct"]
        if "fraud_detected" not in values and abs(hits - round(hits)) < 1e-3:
            values["fraud_detected"] = float(round(hits))
        if "fraud_detected" in values:
            tp = values["fraud_detected"]
            fp = values.setdefault("false_positives", k - tp)
            if not (0 <= tp <= k and abs(tp + fp - k) < 1e-6):
                raise ValueError(f"Inconsistent review counts: {row}")
            if abs(tp - hits) >= 1e-3:
                raise ValueError(f"Inconsistent precision: {row}")
    return {f"{split}_{key}": value for key, value in values.items()}


@dataclass
class Run:
    experiment: str
    name: str
    source: str
    model: str
    params: dict = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    source_rows: list[dict] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    history: str | None = None

    def identity(self, root: Path) -> str:
        """Content-addressed import: changed results become new historical revisions."""
        payload = {**vars(self), "file_sha256": {
            f: hashlib.sha256((root / f).read_bytes()).hexdigest()
            for f in sorted(set(self.files + ([self.history] if self.history else [])))
        }}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def make_run(experiment, name, source, model, *, seed=None, kind="historical",
             stage=None, protocol=None):
    params = {"review_rate": 0.01}
    if seed is not None:
        params["seed"] = int(seed)
    tags = {"model": model, "run_kind": kind, "source_table": source,
            "origin": "imported_historical_results", "test_previously_inspected": "true"}
    if stage:
        tags["stage"] = stage
    if protocol:
        tags["training_protocol"] = protocol
    return Run(EXPERIMENT_PREFIX + experiment, name, source, model, params=params, tags=tags)


def add_row(run, row, split):
    run.source_rows.append(row)
    run.metrics.update(metrics_for(row, split))
    # These are observed stopping points, not declared training hyperparameters.
    for name, aliases in {"best_epoch": ("best_epoch", "Best Epoch"),
                          "best_iteration": ("best_iteration",),
                          "total_epochs": ("total_epochs",),
                          "n_features": ("Features",),
                          "learning_rate": ("learning_rate",),
                          "dropout": ("dropout",),
                          "weight_decay": ("weight_decay",),
                          "scheduler": ("scheduler",)}.items():
        value = first(row, aliases)
        if value is not None:
            run.params[name] = value


def add_original_runs(root, result):
    baseline = "02-tabular_baseline/baseline_config.json"
    cfg = config(root, baseline)
    ensemble = "09-ensemble/final_ensemble_config.json"
    original_tables = [
        ("02", "02-tabular_baseline/metrics.csv", None, "full_train"),
        ("03", "03-tabnet/metrics.csv", {"TabNet", "LightGBM + CatBoost + TabNet"}, "full_train"),
        ("05", "05-graphsage/validation_metrics.csv", None, "full_train"),
        ("05", "05-graphsage/mlp_graphsage_comparison.csv", {"Control MLP"}, "full_train"),
        ("06", "06-connectivity/lightgbm_connectivity_metrics.csv", {"LightGBM + Connectivity"}, "full_train"),
        ("07", "07-hybrid/tabnet_connectivity_metrics.csv", {"TabNet + Connectivity"}, "full_train"),
        ("08", "08-graphsage_hybrid/hybrid_models_comparison.csv", None, "train_b"),
        ("09", "09-ensemble/final_validation_metrics.csv", None, None),
    ]
    for stage, source, include, protocol in original_tables:
        for row in rows(root, source):
            model = first(row, ("model", "Model", ""))
            if include is not None and model not in include:
                continue
            run = make_run("01 Original validation", f"{stage} | {model}", source, model,
                           seed=42, stage=stage, protocol=protocol)
            add_row(run, row, "val")
            if stage == "02":
                run.files.append(baseline)
                if model in ("LightGBM", "CatBoost"):
                    run.params.update({k: v for k, v in cfg[model.lower()]["params"].items()
                                       if v is not None})
                    run.files.append(f"02-tabular_baseline/{model.lower()}_importance.png")
                if model == "LightGBM + CatBoost":
                    run.params.update(cfg["ensemble"])
                    run.files.append("02-tabular_baseline/precision_recall_curves.png")
            if stage == "03" and model == "TabNet":
                run.history = "03-tabnet/training_history.csv"
                run.files += ["03-tabnet/tabnet_importance.csv", "03-tabnet/step_importance.csv"]
            if stage == "05":
                run.history = ("05-graphsage/control_mlp_history.csv" if model == "Control MLP"
                               else "05-graphsage/training_history.csv")
            if stage == "09":
                run.files.append(ensemble)
                weights = config(root, ensemble)["models"].get(model, {})
                # Identity entry is a precomputed component, not a true fusion weight.
                if weights and weights != {model: 1.0}:
                    run.params.update({f"weight_{k}": v for k, v in weights.items()})
                if model == "ensemble_lgb_cb":
                    run.params.update(cfg["ensemble"])
                if model == "ensemble_lgb_cb_tabnet":
                    run.params.update(lightgbm_weight=0.4, catboost_weight=0.4, tabnet_weight=0.2)
                if model == "ensemble_graphsage_ap":
                    run.files += ["09-ensemble/final_models_comparison.png",
                                  "09-ensemble/budget_comparison.png"]
            result.append(run)


def add_graph_tuning(root, result):
    for filename, kind in [("lr_comparison.csv", "learning_rate"),
                           ("regularization_comparison.csv", "regularization")]:
        source = f"05-graphsage/{filename}"
        for row in rows(root, source):
            label = row.get("experiment") or f"lr={row['learning_rate']}"
            run = make_run("02 GraphSAGE tuning", f"{kind} | {label}", source, "GraphSAGE",
                           seed=42, stage="05", protocol="full_train")
            run.tags["tuning_series"] = kind
            add_row(run, row, "val")
            if kind == "learning_rate" or label == "baseline_tuned":
                lr = float(row["learning_rate"])
                run.history = f"05-graphsage/history_lr_{lr:.4f}".rstrip("0").rstrip(".") + ".csv"
                # 0.001 is the base history; all other files use their literal LR.
                if lr == 0.001:
                    run.history = "05-graphsage/history_lr_0.001.csv"
            else:
                run.history = f"05-graphsage/history_{label}.csv"
            result.append(run)


def add_original_test(root, result):
    source = "повторная_оценка/тест/final_model_comparison.csv"
    for row in rows(root, source):
        run = make_run("03 Original test", row["Model"], source, row["Model"], seed=42,
                       stage="10", protocol=row["Training Protocol"])
        add_row(run, row, "test")
        run.metrics["val_average_precision"] = float(row["Validation AP"])
        run.tags["model_group"] = row["Group"]
        run.files.append("publication/protocol.json")
        result.append(run)
    source = "повторная_оценка/тест/fixed_ensemble_comparison.csv"
    grouped = defaultdict(list)
    for row in rows(root, source):
        grouped[row["Модель"]].append(row)
    for model, group in grouped.items():
        run = make_run("03 Original test", f"Fixed | {model}", source, model, seed=42, stage="10")
        for row in group:
            add_row(run, row, PERIODS[row["Выборка"]])
        run.files += ["publication/protocol.json", "09-ensemble/final_ensemble_config.json"]
        result.append(run)


def repeat_history(model, seed):
    names = {
        "CatBoost": "cat", "GraphSAGE этапа 05": "full_graph", "TabNet этапа 03": "tabnet_full",
        "Ранняя GraphSAGE": "graph", "LightGBM + GraphSAGE": "lgb_repeated_graph",
        "TabNet без векторов": "tabnet_control", "TabNet + GraphSAGE": "tabnet_graph",
        "TabNet + MLP": "tabnet_mlp",
    }
    if model == "TabNet + MLP" and seed == 42:
        return "publication/tabnet_mlp_42.csv"
    if model == "Ранняя MLP":
        return f"publication/encoder_{seed}.csv"
    if model == "LightGBM + MLP":
        return f"publication/lgb_mlp_{seed}.csv"
    if model == "LightGBM без векторов" and seed != 42:
        return f"publication/lgb_control_{seed}.csv"
    if model in names:
        return f"publication/repeats/{names[model]}_{seed}.csv"
    return None


def add_seed_series(root, result, *, resnet=False):
    if resnet:
        source = "12-resnet/tables/metrics.csv"
        summary = "12-resnet/tables/statistics.csv"
        protocol = "12-resnet/protocol.json"
        exp, stage, series = "05 ResNet comparison", "12", "resnet"
        modes = {"ResNet": "full", "ResNet · Train B без вектора": "control",
                 "ResNet · Train B + MLP": "mlp", "ResNet · Train B + GraphSAGE": "graph"}
    else:
        source = "publication/tables/seed_metrics.csv"
        summary = "publication/tables/seed_statistics.csv"
        protocol = "publication/protocol.json"
        exp, stage, series = "04 Seed stability", "11", "seed_stability"
    grouped = defaultdict(list)
    for row in rows(root, source):
        grouped[(row["model"], int(row["seed"]))].append(row)
    for (model, seed), group in sorted(grouped.items()):
        run = make_run(exp, f"{model} | seed={seed}", source, model, seed=seed,
                       kind="seed_run", stage=stage)
        run.tags["series"] = series
        run.files.append(protocol)
        for row in group:
            add_row(run, row, PERIODS[row["period"]])
        if resnet and model in modes:
            mode = modes[model]
            run.params["mode"] = mode
            run.tags["training_protocol"] = "full_train" if mode == "full" else "train_b"
            run.params.update({k: config(root, protocol)[k] for k in
                               ("width", "blocks", "embedding_dim", "dropout", "batch_size",
                                "epochs", "patience", "optimizer", "lr", "weight_decay", "device")})
            run.history = f"12-resnet/{mode}_{seed}.csv"
        elif resnet:
            run.tags["reused_comparator"] = "true"
        else:
            run.files.append("publication/repeats/design.json")
            run.history = repeat_history(model, seed)
        if model in ("Два бустинга", "Два бустинга, LightGBM фиксирован"):
            run.params.update(lightgbm_weight=0.5, catboost_weight=0.5)
        elif model in ("Бустинги + ResNet", "Бустинги + TabNet"):
            run.params.update(lightgbm_weight=0.4, catboost_weight=0.4, network_weight=0.2)
        elif model in ("Смесь с GraphSAGE", "Смесь, бустинги фиксированы"):
            run.params.update(boosters_weight=0.9, graphsage_weight=0.1)
        result.append(run)

    grouped = defaultdict(list)
    for row in rows(root, summary):
        grouped[row["model"]].append(row)
    for model, group in sorted(grouped.items()):
        if any(int(row["runs"]) != 3 for row in group):
            raise ValueError(f"Incomplete three-seed summary: {series} {model}")
        run = make_run("06 Three-seed summaries", f"{series} | {model}", summary, model,
                       kind="seed_summary", stage=stage)
        run.tags["series"] = series
        run.params["n_seeds"] = 3
        run.params["seeds"] = "42,123,2026"
        run.files.append(protocol)
        for row in group:
            run.source_rows.append(row)
            for metric, key in SUMMARY_METRICS.items():
                value = number(row.get(key))
                if value is not None:
                    run.metrics[f"{PERIODS[row['period']]}_{metric}"] = value
        if model == "Два бустинга":
            if resnet:
                run.files += ["12-resnet/tables/summary.md", "12-resnet/tables/paired_differences.png",
                              "12-resnet/tables/paired_summary.csv", "12-resnet/tables/learning_curves.png"]
            else:
                run.files += ["publication/tables/summary.md", "publication/tables/seed_differences.png",
                              "publication/tables/seed_paired_summary.csv"]
        result.append(run)


def build_runs(root: Path = ARTIFACTS) -> list[Run]:
    result = []
    add_original_runs(root, result)
    add_graph_tuning(root, result)
    add_original_test(root, result)
    add_seed_series(root, result)
    add_seed_series(root, result, resnet=True)
    keys = [(r.experiment, r.name) for r in result]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate run names within an experiment")
    for run in result:
        if not run.metrics:
            raise ValueError(f"No metrics: {run.name}")
        for path in run.files + ([run.history] if run.history else []):
            if not (root / path).is_file():
                raise FileNotFoundError(root / path)
    return result


def history_points(root, source):
    """Keep learning-curve metrics separate from final selected-run metrics."""
    for i, row in enumerate(rows(root, source), start=1):
        step = int(float(first(row, ("epoch", "iteration")) or i))
        for key, name in HISTORY_METRICS.items():
            value = number(row.get(key))
            if value is not None:
                yield f"history_{name}", value, step


def import_runs(runs, tracking_uri, root=ARTIFACTS, artifact_location=None):
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param

    client = MlflowClient(tracking_uri=tracking_uri)
    experiments = {}
    imported = skipped = 0
    for run in runs:
        if run.experiment not in experiments:
            existing = client.get_experiment_by_name(run.experiment)
            location = None
            if artifact_location:
                location = (artifact_location / run.experiment.split(" / ")[-1].replace(" ", "_")).as_uri()
            experiments[run.experiment] = (existing.experiment_id if existing else
                                            client.create_experiment(run.experiment, artifact_location=location))
        exp_id = experiments[run.experiment]
        digest = run.identity(root)
        existing = client.search_runs([exp_id], filter_string=f"tags.import_id = '{digest}'",
                                      max_results=100)
        if any(r.info.status == "FINISHED" for r in existing):
            skipped += 1
            continue
        info = client.create_run(exp_id, tags={**run.tags, "import_id": digest},
                                 run_name=run.name).info
        try:
            now = int(time.time() * 1000)
            client.log_batch(info.run_id, params=[Param(k, str(v)) for k, v in run.params.items()],
                             metrics=[Metric(k, v, now, 0) for k, v in run.metrics.items()],
                             synchronous=True)
            if run.history:
                batch = [Metric(k, v, now, step) for k, v, step in history_points(root, run.history)]
                for i in range(0, len(batch), 500):
                    client.log_batch(info.run_id, metrics=batch[i:i+500], synchronous=True)
            client.log_text(info.run_id, json.dumps(run.source_rows, ensure_ascii=False, indent=2),
                            "provenance/source_rows.json")
            for path in sorted(set(run.files + ([run.history] if run.history else []))):
                client.log_artifact(info.run_id, str(root / path), f"source/{Path(path).parent.as_posix()}")
            client.set_terminated(info.run_id, status="FINISHED")
            imported += 1
            print(f"Imported: {run.experiment} — {run.name}", flush=True)
        except Exception:
            client.set_terminated(info.run_id, status="FAILED")
            raise
    print(f"Imported: {imported}; already imported: {skipped}; total: {len(runs)}", flush=True)
    return imported, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate sources; no MLflow installation needed")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"),
                        help="Default: local SQLite in mlflow_store/")
    args = parser.parse_args()
    runs = build_runs()
    for name, count in sorted(Counter(r.experiment for r in runs).items()):
        print(f"{name}: {count} runs")
    print(f"Total: {len(runs)} runs")
    if args.dry_run:
        for run in runs:
            run.identity(ARTIFACTS)
            if run.history:
                if not list(history_points(ARTIFACTS, run.history)):
                    raise ValueError(f"No learning-curve points: {run.history}")
        print("Dry run OK; no tracking data written.")
        return
    if args.tracking_uri:
        import_runs(runs, args.tracking_uri)
    else:
        STORE.mkdir(exist_ok=True)
        path = STORE / "artifacts"
        path.mkdir(exist_ok=True)
        import_runs(runs, f"sqlite:///{STORE / 'mlflow.db'}", artifact_location=path)


if __name__ == "__main__":
    main()
