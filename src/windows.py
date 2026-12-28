"""Сравнение трёх вариантов LightGBM на последовательных валидационных окнах."""
import argparse
import json
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from hybrids import ROOT, OUT, PLAN, A, TRAIN, DEV, CFG, embedding

PARAMS = json.loads((OUT / "windows.json").read_text())


def run(threads):
    p = joblib.load(ROOT / CFG["lightgbm_params"])
    frame = pd.read_parquet(ROOT / PLAN["source"], columns=p["feature_cols"] +
                            ["TransactionDT", "TransactionID", "split", "isFraud"])
    ids = frame.TransactionID.iloc[A:].to_numpy(copy=True)
    assert frame.TransactionID.is_unique and frame.TransactionDT.is_monotonic_increasing
    assert frame.split.iloc[A:TRAIN].eq("train").all() and frame.split.iloc[TRAIN:DEV].eq("val").all()
    data = frame.iloc[A:DEV].reset_index(drop=True)
    del frame
    b = TRAIN-A
    times = data.TransactionDT.to_numpy()
    y = data.isFraud.to_numpy()
    n = PARAMS["windows"]
    cuts = [b] + [int(np.searchsorted(times, times[b+(len(data)-b)*i//n])) for i in range(1,n)] + [len(data)]
    assert all(times[i-1]<times[i] for i in cuts[:-1])
    seed = PARAMS["seed"]
    for col in p["num_cols"]:
        data[col] = data[col].replace([np.inf,-np.inf], np.nan).astype('float32')
    for j, (start, stop) in enumerate(zip(cuts, cuts[1:]), 1):
        base = data[p["feature_cols"]].iloc[:stop].copy()
        for col in p["cat_cols"]:
            raw = base[col].astype("string")
            base[col] = pd.Categorical(raw, categories=raw.iloc[:start].dropna().unique().tolist())
        weight = np.sqrt((y[:start]==0).sum()/(y[:start]==1).sum())
        params = dict(p["params"], n_estimators=PARAMS["n_estimators"], random_state=seed,
                      scale_pos_weight=weight, n_jobs=threads)
        result = pd.DataFrame({"TransactionID":ids[start:stop], "window":j, "training_size":start})
        for mode in PARAMS["modes"]:
            if mode == "control":
                x = base
            else:
                z = embedding(mode, seed, ids)[:stop].copy()
                x = pd.concat([base, pd.DataFrame(z, columns=[f"emb_{i}" for i in range(z.shape[1])])], axis=1)
            print("Окно", j, mode, start, stop-start, flush=True)
            model = lgb.LGBMClassifier(**params)
            model.fit(x.iloc[:start], y[:start], categorical_feature=p["cat_cols"])
            result[mode] = model.predict_proba(x.iloc[start:stop])[:,1]
            del model, x
        result.to_parquet(OUT / f"window_{j}.parquet", index=False)
        del base


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,default=4)
    run(parser.parse_args().threads)
