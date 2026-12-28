"""Этап 12. Обучение табличной ResNet на данных и представлениях этапа 11."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from hybrids import ROOT, A, TRAIN, DEV, TOTAL, PLAN, data, embedding

OUT = ROOT / "12-resnet"
PROTOCOL = OUT / "protocol.json"
CFG = json.loads(PROTOCOL.read_text(encoding="utf-8"))
SIGNATURE = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
assert CFG["seeds"] == PLAN["seeds"] and CFG["boundaries"] == PLAN["boundaries"]


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.branch = nn.Sequential(
            nn.BatchNorm1d(width), nn.Linear(width, width), nn.ReLU(),
            nn.Dropout(CFG["dropout"]), nn.Linear(width, width)
        )

    def forward(self, x):
        return x + self.branch(x)


class TabularResNet(nn.Module):
    def __init__(self, n_numeric, cardinalities):
        super().__init__()
        d, width = CFG["embedding_dim"], CFG["width"]
        # У каждого поля своя часть таблицы, включая коды неизвестного и пропуска.
        offsets = np.cumsum([0] + list(cardinalities[:-1]))
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        self.lookup = nn.Embedding(sum(cardinalities), d)
        nn.init.normal_(self.lookup.weight, std=0.1)
        self.projection = nn.Linear(n_numeric + d * len(cardinalities), width)
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(CFG["blocks"])))
        self.head = nn.Sequential(nn.BatchNorm1d(width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x, categories):
        vectors = self.lookup(categories + self.offsets).flatten(1)
        h = self.projection(torch.cat([x, vectors], dim=1))
        return self.head(self.blocks(h)).flatten()


def prepare(full):
    # Те же словари, медианы и масштабы, что у TabNet в соответствующей серии.
    p, df, ids, labels = data("tabnet", full=full)
    assert p["category_dropout"] == CFG["category_dropout"]
    assert [p["feature_cols"][j] for j in p["cat_idxs"]] == p["cat_cols"]
    assert (p["unknown_index"], p["missing_index"]) == (0, 1)
    n = TRAIN if full else TRAIN - A
    num = np.empty((len(df), len(p["num_cols"])), np.float32)
    cat = np.empty((len(df), len(p["cat_cols"])), np.int64)
    for j, col in enumerate(p["num_cols"]):
        v = df[col].to_numpy(dtype=np.float64, copy=True)
        spec = p["num_preprocessing"][col]
        v[~np.isfinite(v)] = spec["median"]
        num[:, j] = (v - spec["mean"]) / spec["scale"]
    for j, col in enumerate(p["cat_cols"]):
        v = df[col].astype("string")
        cat[:, j] = v.map(p["category_maps"][col]).fillna(0).mask(v.isna(), 1)
        assert cat[:, j].min() >= 0 and cat[:, j].max() < p["cat_dims"][j]
        assert not (cat[:n, j] == 0).any()
    assert np.isfinite(num).all() and len(labels) == n + DEV - TRAIN
    return num, cat, p["cat_dims"], ids, torch.tensor(labels, dtype=torch.float32), n


@torch.inference_mode()
def predict(model, x, c, start, end):
    model.eval()
    pieces = []
    for i in range(start, end, CFG["batch_size"]):
        sl = slice(i, min(i + CFG["batch_size"], end))
        pieces.append(model(x[sl], c[sl]).sigmoid().numpy())
    return np.concatenate(pieces)


def save_state(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def fit(mode, seed, arrays):
    base, cat, dims, ids, y, n = arrays
    prefix = OUT / f"{mode}_{seed}"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    masked = cat.copy()
    for j in range(cat.shape[1]):
        v = masked[:n, j]
        v[(v >= 2) & (rng.random(n) < CFG["category_dropout"])] = 0
    categories = torch.from_numpy(masked)
    features = base
    scaling = {}
    if mode in ("mlp", "graph"):
        z = embedding("mlp" if mode == "mlp" else "repeated_graph", seed, ids)
        scaler = StandardScaler().fit(z[:n])
        scaling = {"mean": torch.from_numpy(scaler.mean_), "scale": torch.from_numpy(scaler.scale_)}
        features = np.column_stack([base, scaler.transform(z)])
    x = torch.from_numpy(features)
    model = TabularResNet(x.shape[1], dims)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    positives = int(y[:n].sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(((n - positives) / positives)**0.5))
    history, best, chosen = [], -1., 0
    checkpoint = prefix.with_suffix(".resume.pt")
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["protocol"] == SIGNATURE
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, best, chosen = state["history"], state["best"], state["chosen"]
        torch.set_rng_state(state["rng"])
    print(prefix.name, "строк", n, "сохранено эпох", len(history), flush=True)
    for epoch in range(len(history)+1, CFG["epochs"]+1):
        if len(history) - chosen >= CFG["patience"]:
            break
        tic = time.monotonic()
        model.train()
        for idx in torch.randperm(n).split(CFG["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x[idx], categories[idx]), y[idx])
            loss.backward()
            opt.step()
        val = predict(model, x, categories, n, len(y))
        ap = float(average_precision_score(y[n:].numpy(), val))
        if ap > best:
            best, chosen = ap, epoch
            save_state(dict(model=model.state_dict(), protocol=SIGNATURE, seed=seed, mode=mode,
                            epoch=chosen, ap=best, scaling=scaling), prefix.with_suffix(".pt"))
        history.append(dict(epoch=epoch, val_ap=ap))
        save_state(dict(model=model.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                        protocol=SIGNATURE, history=history, best=best, chosen=chosen), checkpoint)
        print(prefix.name, epoch, round(ap, 6), "лучшая эпоха", chosen, round(time.monotonic()-tic, 1), flush=True)
    state = torch.load(prefix.with_suffix(".pt"), map_location="cpu", weights_only=True)
    assert state["epoch"] == chosen and state["protocol"] == SIGNATURE
    model.load_state_dict(state["model"])
    scores = predict(model, x, categories, n, len(ids))
    assert np.isfinite(scores).all() and len(scores) == TOTAL - TRAIN
    assert abs(average_precision_score(y[n:].numpy(), scores[:DEV-TRAIN]) - best) < 1e-6
    pd.DataFrame(history).assign(selected=lambda h: h.epoch == chosen, protocol=SIGNATURE).to_csv(
        prefix.with_suffix(".csv"), index=False)
    tmp = prefix.with_suffix(".partial.parquet")
    pd.DataFrame(dict(TransactionID=ids[n:], score=scores)).to_parquet(tmp, index=False)
    tmp.replace(prefix.with_suffix(".parquet"))
    checkpoint.unlink(missing_ok=True)
    print("Готово", prefix.name, best, flush=True)


def run(modes, seeds):
    torch.set_num_threads(1)
    for full in (True, False):
        tasks = [(mode, seed) for seed in seeds for mode in modes
                 if (mode == "full") == full and not (OUT / f"{mode}_{seed}.parquet").exists()]
        if tasks:
            arrays = prepare(full)
            for mode, seed in tasks:
                fit(mode, seed, arrays)
            del arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", choices=CFG["modes"], default=CFG["modes"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=CFG["seeds"], default=CFG["seeds"])
    args = parser.parse_args()
    run(args.modes, args.seeds)
