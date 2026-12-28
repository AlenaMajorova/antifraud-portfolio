"""Оценки ранней MLP по сохранённым 64-мерным векторам и последнему слою."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1] / "artifacts"
WORK=ROOT/"publication"
PLAN=json.loads((WORK/"protocol.json").read_text())
_,early,a,train,dev,total=PLAN["boundaries"]


@torch.inference_mode()
def export():
    torch.set_num_threads(1)
    ids=pd.read_parquet(ROOT/PLAN["source"],columns=["TransactionID"]).TransactionID
    for seed in PLAN["seeds"]:
        ckpt=torch.load(WORK/f"mlp_{seed}.pt",map_location="cpu",weights_only=True)
        assert ckpt["seed"]==seed
        hist=pd.read_csv(WORK/f"encoder_{seed}.csv")
        assert hist.loc[hist.inner_val_ap.idxmax(),"epoch"]==ckpt["best_epoch"]
        layer=ckpt["state"]
        with np.load(WORK/f"mlp_{seed}.npz") as src:
            assert np.array_equal(src["ids"],ids.iloc[a:])
            z=torch.from_numpy(src["z"][train-a:])
        p=torch.nn.functional.linear(z,layer["head.weight"],layer["head.bias"]).sigmoid().flatten().numpy()
        assert len(p)==total-train and np.isfinite(p).all()
        pd.DataFrame(dict(TransactionID=ids.iloc[train:].to_numpy(),score=p)).to_parquet(
            WORK/f"repeats/early_mlp_{seed}.parquet",index=False)
        print("Готово",seed,ckpt["best_epoch"])


if __name__=="__main__":
    export()
