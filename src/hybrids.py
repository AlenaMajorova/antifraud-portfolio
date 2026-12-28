"""Второй этап эксперимента. Запускать из корня проекта после encoder.py."""
import argparse
import json
import random
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
OUT = ROOT / "publication"
ART = ROOT / "08-graphsage_hybrid"
PLAN = json.loads((OUT / "protocol.json").read_text())
_, EARLY, A, TRAIN, DEV, TOTAL = PLAN["boundaries"]
B, V = TRAIN - A, DEV - A
CFG = PLAN["stage_b"]


def data(kind, full=False):
    if full:
        assert kind=="tabnet"
        prep = joblib.load(ROOT / "03-tabnet/preprocessing.joblib")
        assert (prep["unknown_index"], prep["missing_index"]) == (0, 1)
    else:
        prep = joblib.load(ART / f"{kind}_hybrid_preprocessing.joblib")
        assert (prep["n_train_a"], prep["n_train"], prep["n_dev"]) == (A, TRAIN, DEV)
    frame = pd.read_parquet(ROOT / PLAN["source"], columns=prep["feature_cols"] + [
        "TransactionID", "TransactionDT", "split", "isFraud"])
    assert len(frame) == TOTAL and frame.TransactionID.is_unique
    t = frame.TransactionDT.values
    assert np.all(t[1:] >= t[:-1]) and all(t[k-1] < t[k] for k in [EARLY, A, TRAIN, DEV])
    start = 0 if full else A
    assert frame.split.iloc[start:TRAIN].eq("train").all() and frame.split.iloc[TRAIN:DEV].eq("val").all()
    assert frame.split.iloc[DEV:].eq("test").all()
    data = frame.iloc[start:].reset_index(drop=True)
    ids = data.TransactionID.values.copy()
    # До фиксации моделей используются только метки обучения и валидации.
    labels = data.isFraud.iloc[:DEV-start].to_numpy(dtype=np.int64, copy=True)
    assert labels[A-start:TRAIN-start].sum() == 4821 and labels[TRAIN-start:].sum() == 3042
    return prep, data[prep["feature_cols"]].copy(), ids, labels


def embedding(kind, seed, ids):
    if kind == "graph":
        z = pd.read_parquet(ROOT / CFG["graph_embeddings"])
        assert np.array_equal(z.TransactionID, ids)
        a = z.filter(regex="^graph_emb_").to_numpy(dtype=np.float32)
    else:
        path = OUT / (f"repeats/graph_{seed}.npz" if kind == "repeated_graph" else f"mlp_{seed}.npz")
        with np.load(path) as src:
            assert np.array_equal(src["ids"], ids)
            a = src["z"]
    assert a.shape == (TOTAL-A, 64) and np.isfinite(a).all()
    return a


def save(tag, ids, scores, history, best, labels, train_size=B):
    assert scores.shape == (TOTAL-TRAIN,) and np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    ap = average_precision_score(labels[train_size:], scores[:DEV-TRAIN])
    assert abs(history[best-1] - ap) < 1e-4
    pd.DataFrame({"iteration": np.arange(1, len(history)+1), "val_ap": history,
                  "selected": np.arange(1, len(history)+1) == best}).to_csv(OUT / f"{tag}.csv", index=False)
    target = OUT / f"{tag}.parquet"
    temporary = target.with_suffix(".partial.parquet")
    pd.DataFrame({"TransactionID": ids[train_size:], "score": scores}).to_parquet(temporary, index=False)
    temporary.replace(target)
    print("Готово", tag, "валидация", ap, "итерация", best, flush=True)


def lightgbm(runs, threads):
    import lightgbm as lgb
    p, x, ids, y = data("lightgbm")
    for col in p["cat_cols"]:
        raw = x[col].astype("string")
        assert set(raw.iloc[:B].dropna().unique()) == set(p["category_maps"][col])
        x[col] = pd.Categorical(raw, categories=p["category_maps"][col])
    for col in p["num_cols"]:
        x[col] = x[col].replace([np.inf, -np.inf], np.nan).astype("float32")
    base = x.copy()
    del x
    for mode, seed in runs:
        assert seed in PLAN["seeds"] and mode in ("control", "graph", "mlp", "repeated_graph")
        tag = ("repeats/" if mode == "repeated_graph" else "") + f"lgb_{mode}_{seed}"
        print("Старт", tag, flush=True)
        if mode == "control":
            x = base
        else:
            z = embedding(mode, seed, ids)
            x = pd.concat([base, pd.DataFrame(z, columns=[f"{mode}_emb_{i:02d}" for i in range(64)])], axis=1)
        params = dict(p["params"], random_state=seed, n_jobs=threads)
        model = lgb.LGBMClassifier(**params)
        history = {}
        model.fit(x.iloc[:B], y[:B], eval_set=[(x.iloc[B:V], y[B:])],
                  eval_names=["val"], categorical_feature=p["cat_cols"],
                  callbacks=[lgb.early_stopping(CFG["lightgbm_patience"], first_metric_only=True),
                             lgb.record_evaluation(history), lgb.log_evaluation(period=200)])
        best = model.best_iteration_
        model.booster_.save_model(str(OUT / f"{tag}.txt"), num_iteration=best)
        scores = model.predict_proba(x.iloc[B:], num_iteration=best)[:, 1]
        save(tag, ids, scores, history["val"]["average_precision"], best, y)
        del model, x


def tabnet(mode="mlp", seed=None, repeat=False):
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier
    from pytorch_tabnet.metrics import Metric

    class AveragePrecision(Metric):
        def __init__(self):
            self._name = "average_precision"
            self._maximize = True

        def __call__(self, y_true, y_score):
            return average_precision_score(y_true, y_score[:, 1])

    torch.set_num_threads(1)
    if seed is None:
        seed = CFG["tabnet_seed"]
    assert seed in PLAN["seeds"] and mode in ("control", "graph", "mlp", "full")
    tag = ("repeats/" if repeat else "") + f"tabnet_{mode}_{seed}"
    print("Старт", tag, flush=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    full = mode == "full"
    p, df, ids, y = data("tabnet", full=full)
    train_size, dev_size = (TRAIN, DEV) if full else (B,V)
    x = np.empty((len(df), 432 if mode in ("control","full") else 496), dtype=np.float32)
    for j, col in enumerate(p["feature_cols"]):
        if col in p["cat_cols"]:
            raw = df[col].astype("string")
            x[:, j] = raw.map(p["category_maps"][col]).fillna(0).mask(raw.isna(), 1)
        else:
            v = df[col].to_numpy(dtype=np.float64, copy=True)
            spec = p["num_preprocessing"][col]
            v[~np.isfinite(v)] = spec["median"]
            x[:, j] = (v - spec["mean"]) / spec["scale"]
    del df
    if mode in ("graph","mlp"):
        z = embedding("repeated_graph" if mode=="graph" else mode, seed, ids)
        scaler = StandardScaler().fit(z[:train_size])
        x[:, 432:] = scaler.transform(z)
        joblib.dump(scaler, OUT / (f"{tag}_scaler.joblib" if repeat else "tabnet_mlp_scaler.joblib"))
        del z
    assert np.isfinite(x).all()
    rng = np.random.default_rng(seed)
    for j in p["cat_idxs"]:
        col = x[:train_size, j]
        col[(col >= 2) & (rng.random(train_size) < p["category_dropout"])] = 0
    ratio = np.sqrt((y[:train_size] == 0).sum() / (y[:train_size] == 1).sum())
    loss = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, ratio], dtype=torch.float32))
    model = TabNetClassifier(n_d=32, n_a=32, n_steps=5, gamma=1.3, n_shared=2, n_independent=2,
                             cat_idxs=list(p["cat_idxs"]), cat_dims=list(p["cat_dims"]),
                             cat_emb_dim=list(p["cat_emb_dims"]), lambda_sparse=1e-3, mask_type="sparsemax",
                             optimizer_fn=torch.optim.Adam, optimizer_params={"lr": 0.02},
                             scheduler_fn=torch.optim.lr_scheduler.StepLR,
                             scheduler_params={"step_size": 10, "gamma": 0.8},
                             clip_value=1.0, seed=seed, verbose=1, device_name="cpu")
    from pytorch_tabnet.callbacks import Callback, EarlyStopping, LRSchedulerCallback
    checkpoint = OUT / f"{tag}.resume.pt"

    class EpochCheckpoint(Callback):
        """Сохраняет эпохи CPU вместе с порядком пакетов и состоянием ранней остановки."""
        def on_train_begin(self, logs=None):
            callbacks = self.trainer._callback_container.callbacks
            self.stop = next(c for c in callbacks if isinstance(c, EarlyStopping))
            self.lr = next(c.scheduler for c in callbacks if isinstance(c, LRSchedulerCallback))
            self.offset = 0
            if not checkpoint.exists():
                return
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            assert saved["tag"] == tag
            self.trainer.network.load_state_dict(saved["network"])
            self.trainer._optimizer.load_state_dict(saved["optimizer"])
            self.lr.load_state_dict(saved["lr"])
            self.trainer.history.history = saved["history"]
            for k, v in saved["stop"].items():
                setattr(self.stop, k, v)
            self.offset = len(saved["history"]["loss"])
            self.trainer.max_epochs -= self.offset
            if self.stop.stopped_epoch:
                self.trainer.max_epochs = 0
            torch.set_rng_state(saved["rng"])
            print("Восстановлено эпох", self.offset, flush=True)

        def on_epoch_end(self, epoch, logs=None):
            stop = {k: getattr(self.stop, k) for k in ("best_weights", "wait", "stopped_epoch")}
            stop["best_loss"] = float(self.stop.best_loss)
            history = {k: list(map(float, v)) for k, v in self.trainer.history.history.items()}
            stop["best_epoch"] = int(np.argmax(history["val_average_precision"]))
            if self.trainer._stop_training:
                stop["stopped_epoch"] = self.offset + epoch
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(dict(tag=tag, history=history, stop=stop, network=self.trainer.network.state_dict(),
                            optimizer=self.trainer._optimizer.state_dict(), lr=self.lr.state_dict(),
                            rng=torch.get_rng_state()),tmp)
            tmp.replace(checkpoint)

        def on_train_end(self, logs=None):
            self.trainer.best_epoch = int(np.argmax(self.trainer.history["val_average_precision"]))

    model.fit(X_train=x[:train_size], y_train=y[:train_size], eval_set=[(x[train_size:dev_size], y[train_size:])], eval_name=["val"],
              eval_metric=[AveragePrecision], loss_fn=loss, weights=0, max_epochs=CFG["tabnet_epochs"],
              patience=CFG["tabnet_patience"], batch_size=CFG["tabnet_batch"],
              virtual_batch_size=CFG["tabnet_virtual_batch"], num_workers=0, drop_last=True,
              compute_importance=False, callbacks=[EpochCheckpoint()] if repeat else [])
    model.save_model(str(OUT/tag))
    scores = model.predict_proba(x[train_size:])[:, 1]
    save(tag, ids, scores, model.history["val_average_precision"], model.best_epoch+1, y, train_size)
    if repeat:
        checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["lightgbm", "tabnet"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", nargs="+")
    args = parser.parse_args()
    if args.model == "tabnet":
        if args.runs:
            for run in args.runs:
                mode, seed = run.split(":")
                if not (OUT / f"repeats/tabnet_{mode}_{seed}.parquet").exists():
                    tabnet(mode, int(seed), repeat=True)
        else:
            tabnet()
    else:
        pairs = [(m, s) for s in PLAN["seeds"] for m in ("control", "graph", "mlp") if s != 42 or m == "mlp"]
        if args.runs:
            pairs = [(r.split(":")[0], int(r.split(":")[1])) for r in args.runs]
        lightgbm(pairs, args.threads)
