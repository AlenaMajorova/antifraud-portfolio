"""Дополнительные запуски двух бустингов по параметрам этапа 02."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
OUT = ROOT / "publication"
config = json.loads((OUT / "boosters.json").read_text())
plan = json.loads((OUT / "protocol.json").read_text())
p = json.loads((ROOT / config["parameters"]).read_text())
train, dev, total = plan["boundaries"][-3:]


def run(kind, threads):
    df = pd.read_parquet(ROOT / plan["source"], columns=p["feature_cols"] + [
        "TransactionID", "TransactionDT", "split", "isFraud"])
    assert len(df) == total and df.TransactionID.is_unique and df.TransactionDT.is_monotonic_increasing
    assert df.split.iloc[:train].eq('train').all() and df.split.iloc[train:dev].eq('val').all()
    assert df.split.iloc[dev:].eq('test').all()
    ids = df.TransactionID.iloc[train:].values.copy()
    y = df.isFraud.iloc[:dev].values.copy()
    x = df[p["feature_cols"]].copy()
    del df
    cats = p["cat_cols"]
    for col in cats:
        if kind == "lightgbm":
            levels = x[col].iloc[:train].astype("category").cat.categories
            x[col] = pd.Categorical(x[col], categories=levels)
        else:
            x[col] = x[col].astype("string").fillna("__MISSING__").astype(str)
    for col in p["num_cols"]:
        x[col] = x[col].astype("float32")
    if kind == "catboost":
        from catboost import CatBoostClassifier, Pool
        a = Pool(x.iloc[:train], y[:train], cat_features=cats, thread_count=threads)
        b = Pool(x.iloc[train:dev], y[train:], cat_features=cats, thread_count=threads)
        c = Pool(x.iloc[dev:], cat_features=cats, thread_count=threads)
        del x
    else:
        import lightgbm as lgb
    for seed in config[kind + "_cpu"]:
        name = f"{kind}_cpu_{seed}"
        print(name, flush=True)
        if kind == "catboost":
            params = dict(p[kind]["params"], task_type=config["device"], random_seed=seed,
                          thread_count=threads, verbose=50)
            model = CatBoostClassifier(**params)
            model.fit(a, eval_set=b, early_stopping_rounds=config["patience"], use_best_model=True)
            best = model.get_best_iteration()+1
            hist = model.get_evals_result()["validation"]
            values = hist[next(k for k in hist if k.startswith("PRAUC"))]
            scores = np.concatenate([model.predict_proba(block, thread_count=threads)[:,1] for block in (b,c)])
            model.save_model(str(OUT / (name + ".cbm")))
        else:
            params = dict(p[kind]["params"], random_state=seed, n_jobs=threads)
            model = lgb.LGBMClassifier(**params)
            model.fit(x.iloc[:train], y[:train], eval_set=[(x.iloc[train:dev], y[train:])],
                      eval_names=["validation"], categorical_feature=cats,
                      callbacks=[lgb.early_stopping(config["patience"], first_metric_only=True),
                                 lgb.log_evaluation(period=200)])
            best = model.best_iteration_
            values = model.evals_result_["validation"]["average_precision"]
            scores = model.predict_proba(x.iloc[train:], num_iteration=best)[:,1]
            model.booster_.save_model(str(OUT / (name + ".txt")), num_iteration=best)
        assert best == np.argmax(values)+1 and np.isfinite(scores).all()
        it = np.arange(1, len(values)+1)
        pd.DataFrame(dict(iteration=it, validation_metric=values, selected=it==best)).to_csv(
            OUT / (name + ".csv"), index=False)
        pd.DataFrame(dict(TransactionID=ids, score=scores)).to_parquet(OUT / (name + ".parquet"), index=False)
        print("Готово", name, best, flush=True)
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["lightgbm", "catboost"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.model, args.threads)
