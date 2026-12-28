"""Обучение кодировщика без соседей по схеме ноутбука 08."""
import json
from pathlib import Path
import random
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
OUT = ROOT / "publication"
PLAN = json.loads((OUT / "protocol.json").read_text())
_, EARLY, A, TRAIN, DEV, TOTAL = PLAN["boundaries"]
P = PLAN["early_encoder"]


class EarlyMLP(nn.Module):
    """Вместо средних по соседям на вход слоя объединения подаются нули."""
    def __init__(self, prep):
        super().__init__()
        h = P["dimension"]
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, dim)
            for card, dim in zip(prep["cat_cardinalities"], prep["cat_emb_dims"])
        ])
        width = len(prep["num_cols"]) + sum(prep["cat_emb_dims"])
        self.encoder = nn.Sequential(nn.Linear(width, h), nn.LayerNorm(h),
                                     nn.ReLU(), nn.Dropout(P["dropout"]))
        self.fusion = nn.Sequential(nn.Linear(4 * h, h), nn.LayerNorm(h),
                                    nn.ReLU(), nn.Dropout(P["dropout"]))
        self.head = nn.Linear(h, 1)

    def forward(self, x, cat):
        if self.training:
            mask = (cat >= 2) & (torch.rand(cat.shape) < P["unknown_dropout"])
            cat = cat.masked_fill(mask, 1)
        v = [layer(cat[:, j]) for j, layer in enumerate(self.embeddings)]
        h = self.encoder(torch.cat([x, *v], dim=1))
        z = self.fusion(nn.functional.pad(h, (0, 3 * h.shape[1])))
        return self.head(z).flatten(), z


def inputs():
    prep = joblib.load(ROOT / "08-graphsage_hybrid/graphsage_preprocessing.joblib")
    cols = prep["num_cols"] + prep["cat_cols"] + ["isFraud", "TransactionID", "TransactionDT", "split"]
    df = pd.read_parquet(ROOT / PLAN["source"], columns=cols)
    ids = df.TransactionID.to_numpy()
    t = df.TransactionDT.to_numpy()
    assert len(df) == TOTAL and df.TransactionID.is_unique and df.TransactionDT.is_monotonic_increasing
    assert all(t[k-1] < t[k] for k in (EARLY, A, TRAIN, DEV))
    assert df.split.iloc[:TRAIN].eq("train").all() and df.split.iloc[TRAIN:DEV].eq("val").all()
    assert df.split.iloc[DEV:].eq("test").all()
    assert prep["num_scaler"].n_samples_seen_ == EARLY
    x = np.empty((TOTAL, len(prep["num_cols"])), np.float32)
    for j, col in enumerate(prep["num_cols"]):
        a = df[col].to_numpy(dtype=np.float32, copy=True)
        a[~np.isfinite(a)] = prep["num_medians"][col]
        x[:, j] = a
    for k in range(0, TOTAL, 50000):
        x[k:k+50000] = prep["num_scaler"].transform(x[k:k+50000])
    cat = np.empty((TOTAL, len(prep["cat_cols"])), np.int64)
    for j, col in enumerate(prep["cat_cols"]):
        raw = df[col].astype("string")
        mapping = prep["category_maps"][col]
        assert set(raw.iloc[:EARLY].dropna().unique()) == set(mapping)
        cat[:, j] = raw.map(mapping).fillna(1).mask(raw.isna(), 0).to_numpy(dtype=np.int64)
    assert np.isfinite(x).all() and cat.min() >= 0
    y = df.isFraud.iloc[:A].to_numpy(dtype=np.float32)
    assert y[:EARLY].sum() == 8001 and y[EARLY:].sum() == 1716
    return torch.from_numpy(x), torch.from_numpy(cat), torch.from_numpy(y), ids, prep


@torch.inference_mode()
def predict(model, x, c, start, stop, vectors=False):
    model.eval()
    chunks = []
    for i in range(start, stop, P["batch_size"]):
        sl = slice(i, min(i + P["batch_size"], stop))
        logits, z = model(x[sl], c[sl])
        chunks.append((z if vectors else logits.sigmoid()).numpy())
    return np.concatenate(chunks)


def fit(seed, x, c, y, ids, prep):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = EarlyMLP(prep)
    pos = int(y[:EARLY].sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(((EARLY-pos)/pos)**0.5))
    optimizer = torch.optim.AdamW(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    best, best_epoch, history = -1, 0, []
    for epoch in range(1, P["epochs"] + 1):
        tic = time.monotonic()
        model.train()
        for idx in torch.randperm(EARLY).split(P["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x[idx], c[idx])
            loss = loss_fn(logits, y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), P["clip"])
            optimizer.step()
        ap = average_precision_score(y[EARLY:].numpy(), predict(model, x, c, EARLY, A))
        if ap > best:
            best_epoch, best = epoch, ap
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append({"seed": seed, "epoch": epoch, "inner_val_ap": ap})
        print(seed, epoch, round(ap, 6), round(time.monotonic()-tic, 1), flush=True)
        if epoch-best_epoch >= P["patience"]:
            break
    model.load_state_dict(state)
    assert np.isclose(best, average_precision_score(y[EARLY:].numpy(), predict(model, x, c, EARLY, A)))
    z = predict(model, x, c, A, TOTAL, vectors=True)
    assert z.shape == (TOTAL-A, 64) and np.isfinite(z).all()
    torch.save({"state": state, "config": P, "seed": seed, "best_epoch": best_epoch}, OUT/f"mlp_{seed}.pt")
    pd.DataFrame(history).to_csv(OUT/f"encoder_{seed}.csv", index=False)
    np.savez_compressed(OUT/f"mlp_{seed}.npz", ids=ids[A:], z=z)
    print("Готово", seed, best_epoch, best, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    arrays = inputs()
    for seed in PLAN["seeds"]:
        fit(seed, *arrays)
