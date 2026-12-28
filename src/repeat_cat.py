"""Повторение CatBoost этапа 02 на CPU. Метрика обучения не нужна для ранней остановки."""
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
OUT = ROOT / 'publication/repeats'
PLAN = json.loads((OUT.parent/'protocol.json').read_text())
SEEDS = json.loads((OUT/'design.json').read_text())['seeds']
p = json.loads((ROOT/'02-tabular_baseline/baseline_config.json').read_text())
train, dev, total = PLAN["boundaries"][-3:]


def run(threads):
    frame = pd.read_parquet(ROOT/PLAN["source"], columns=p["feature_cols"]+["TransactionID","TransactionDT","isFraud","split"])
    assert frame.TransactionDT.is_monotonic_increasing and frame.TransactionID.is_unique
    assert len(frame)==total and frame.split.iloc[:train].eq("train").all()
    assert frame.split.iloc[train:dev].eq("val").all() and frame.split.iloc[dev:].eq("test").all()
    ids = frame.TransactionID.iloc[train:].to_numpy(copy=True)
    def pool(start, stop):
        x = frame.iloc[start:stop][p['feature_cols']].copy()
        for col in p["cat_cols"]:
            x[col] = x[col].astype("string").fillna("__MISSING__").astype(str)
        for col in p["num_cols"]:
            x[col] = x[col].astype("float32")
        y = frame.isFraud.iloc[start:stop] if stop<=dev else None
        return Pool(x, y, cat_features=p["cat_cols"], thread_count=threads)
    a,b,c = pool(0, train),pool(train,dev),pool(dev,total)
    del frame
    for seed in SEEDS:
        prefix=OUT/f"cat_{seed}"
        if prefix.with_suffix(".parquet").exists():
            continue
        print(prefix,flush=True)
        params=dict(p["catboost"]["params"],task_type='CPU',random_seed=seed,
                    thread_count=threads,verbose=50)
        params['eval_metric'] += ';hints=skip_train~true'
        model=CatBoostClassifier(**params)
        model.fit(a,eval_set=b,early_stopping_rounds=100,use_best_model=True)
        best=model.get_best_iteration()+1
        hist=model.get_evals_result()['validation']
        values=hist[next(k for k in hist if k.startswith('PRAUC'))]
        assert best==np.argmax(values)+1 and model.tree_count_==best
        it=np.arange(1,len(values)+1)
        pd.DataFrame(dict(iteration=it,validation_prauc=values,selected=it==best)).to_csv(prefix.with_suffix('.csv'),index=False)
        model.save_model(str(prefix.with_suffix(".cbm")))
        scores=np.concatenate([model.predict_proba(block,thread_count=threads)[:,1] for block in (b,c)])
        assert len(scores)==len(ids) and np.isfinite(scores).all()
        pd.DataFrame(dict(TransactionID=ids,score=scores)).to_parquet(prefix.with_suffix('.parquet'),index=False)
        print("Готово",seed,best,values[best-1],flush=True)
        del model


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('--threads',type=int,default=5)
    run(parser.parse_args().threads)
