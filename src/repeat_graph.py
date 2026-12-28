"""Повторное обучение раннего Temporal GraphSAGE из этапа 08 на CPU."""
import argparse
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
from encoder import ROOT, PLAN, EARLY, A, TRAIN, DEV, TOTAL, P, inputs

OUT = ROOT/"publication/repeats"
SEEDS = json.loads((OUT/"design.json").read_text())["seeds"]


def build_history():
    """Воспроизводим порядок семплирования и правила строгого прошлого из 08."""
    saved = joblib.load(ROOT/"08-graphsage_hybrid/graphsage_history.joblib")
    entities = saved["entity_config"]
    columns = sorted(set(sum(entities.values(), [])))
    frame = pd.read_parquet(ROOT/PLAN["source"], columns=columns+["TransactionDT","TransactionID"])
    times = frame.TransactionDT.to_numpy()
    rng = np.random.default_rng(42)
    neighbors = np.full((TOTAL, len(entities), 15), -1, dtype=np.int32)
    for j, (entity, cols) in enumerate(entities.items()):
        values = frame[cols].astype("string")
        keys = values[cols[0]]
        for col in cols[1:]:
            keys = keys.str.cat(values[col], sep="|")
        indices = keys.map(saved["entity_maps"][entity]).fillna(-1).to_numpy(dtype=int)
        hist = saved["history_index"][entity]
        starts, idx, stamps = hist["indptr"], hist["txn_idx"], hist["timestamps"]
        assert idx.max()<EARLY and np.array_equal(stamps, times[idx])
        assert np.array_equal(indices[idx], np.repeat(np.arange(len(starts)-1),np.diff(starts)))
        assert len(idx)==np.count_nonzero(indices[:EARLY]>=0)
        for i in np.flatnonzero(indices>=0):
            k = indices[i]
            start, stop = starts[k],starts[k+1]
            n = np.searchsorted(stamps[start:stop], times[i], side="left") if i<EARLY else stop-start
            history = idx[start:start+n]
            if n>15:
                history = rng.choice(history, size=15, replace=False)
            neighbors[i,j,:len(history)] = history
        rows, slots = np.nonzero(neighbors[:,j,:]>=0)
        links = neighbors[rows,j,slots]
        assert (times[links]<times[rows]).all() and np.all(indices[links]==indices[rows])
        print(entity,len(links), flush=True)
    return torch.from_numpy(neighbors),list(entities)


# Те же слои, обработка пустых окрестностей и маскирование категорий, что в 08.
class TransactionEncoder(nn.Module):

    def __init__(
        self,
        num_features,
        cat_cardinalities,
        cat_emb_dims,
        hidden_dim=64,
        dropout=0.2,
        unknown_dropout=0.01
    ):

        super().__init__()

        self.unknown_dropout = unknown_dropout

        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, emb_dim)
            for cardinality, emb_dim in zip(
                cat_cardinalities,
                cat_emb_dims
            )
        ])

        input_dim = num_features + sum(cat_emb_dims)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x_num, x_cat):

        if self.training and self.unknown_dropout > 0:

            dropout_mask = (
                (x_cat >= 2)
                & (
                    torch.rand(
                        x_cat.shape,
                        device=x_cat.device
                    ) < self.unknown_dropout
                )
            )

            x_cat = x_cat.masked_fill(
                dropout_mask, 1
            )

        embeddings = [
            embedding(x_cat[:, i])
            for i, embedding in enumerate(
                self.embeddings
            )
        ]

        x = torch.cat(
            [x_num] + embeddings,
            dim=1
        )

        return self.encoder(x)


class TemporalGraphSAGE(nn.Module):

    def __init__(
        self,
        num_features,
        cat_cardinalities,
        cat_emb_dims,
        entity_types,
        hidden_dim=64,
        dropout=0.2,
        unknown_dropout=0.01
    ):

        super().__init__()

        self.entity_types = list(entity_types)
        self.hidden_dim = hidden_dim

        self.transaction_encoder = TransactionEncoder(
            num_features=num_features,
            cat_cardinalities=cat_cardinalities,
            cat_emb_dims=cat_emb_dims,
            hidden_dim=hidden_dim,
            dropout=dropout,
            unknown_dropout=unknown_dropout
        )

        self.entity_encoders = nn.ModuleDict({
            entity: nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU()
            )
            for entity in self.entity_types
        })

        self.fusion = nn.Sequential(
            nn.Linear(
                hidden_dim * (1 + len(entity_types)),
                hidden_dim
            ),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Linear(
            hidden_dim, 1
        )

    def forward(
        self,
        target_idx,
        x_num,
        x_cat,
        neighbors,
        return_embedding=False
    ):

        batch_neighbors = neighbors[target_idx]

        valid_mask = batch_neighbors >= 0

        safe_neighbors = batch_neighbors.clamp(min=0)

        batch_size = len(target_idx)

        all_indices = torch.cat([
            target_idx,
            safe_neighbors.reshape(-1)
        ])

        unique_indices, inverse = torch.unique(
            all_indices,
            return_inverse=True
        )

        encoded = self.transaction_encoder(
            x_num[unique_indices],
            x_cat[unique_indices]
        )

        target_h = encoded[
            inverse[:batch_size]
        ]

        neighbor_h = encoded[
            inverse[batch_size:]
        ].reshape(
            batch_size,
            len(self.entity_types),
            batch_neighbors.shape[-1],
            self.hidden_dim
        )

        entity_representations = []

        for j, entity in enumerate(self.entity_types):

            mask = valid_mask[:, j, :].unsqueeze(-1)

            h = neighbor_h[:, j, :, :]

            counts = mask.sum(dim=1)

            aggregated = (
                (h * mask).sum(dim=1)
                / counts.clamp(min=1)
            )

            entity_h = self.entity_encoders[
                entity
            ](aggregated)

            # Обнуляем представления пустых соседств
            entity_h = entity_h * (counts > 0)

            entity_representations.append(entity_h)

        z = self.fusion(
            torch.cat(
                [target_h] + entity_representations,
                dim=1
            )
        )

        logits = self.classifier(z).squeeze(-1)

        if return_embedding:
            return logits, z

        return logits


@torch.inference_mode()
def predict(model,x,c,neighbors,begin,end):
    model.eval()
    scores, embeddings = [],[]
    for idx in torch.arange(begin,end).split(P["batch_size"]):
        logits,z = model(idx,x,c,neighbors,return_embedding=True)
        scores.append(logits.sigmoid().numpy())
        if begin>=A:
            embeddings.append(z.numpy())
    return np.concatenate(scores), np.concatenate(embeddings) if embeddings else None


def fit(seed, neighbors, entities, x, c, y, ids, prep):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = TemporalGraphSAGE(x.shape[1], prep["cat_cardinalities"],prep["cat_emb_dims"],
                              entities,P["dimension"],P["dropout"],P["unknown_dropout"])
    pos = int(y[:EARLY].sum())
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(((EARLY-pos)/pos)**0.5))
    optimizer = torch.optim.AdamW(model.parameters(),lr=P["lr"],weight_decay=P["weight_decay"])
    prefix = OUT/f"graph_{seed}"
    best, epoch_best, hist = -1,0,[]
    # Возобновление с последней полной эпохи в том же окружении.
    checkpoint = prefix.with_suffix(".resume.pt")
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["seed"] == seed
        hist, state = saved["history"], saved["best_state"]
        best, epoch_best = saved["best"], saved["chosen"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        del saved
        print("Восстановлено эпох", len(hist), flush=True)
    for epoch in range(len(hist)+1,P["epochs"]+1):
        if len(hist)-epoch_best>=P["patience"]:
            break
        start = time.monotonic()
        model.train()
        for i,idx in enumerate(torch.randperm(EARLY).split(P["batch_size"])):
            optimizer.zero_grad(set_to_none=True)
            logits = model(idx,x,c,neighbors)
            error = loss(logits,y[idx])
            error.backward()
            nn.utils.clip_grad_norm_(model.parameters(), P["clip"])
            optimizer.step()
            if epoch==1 and i==19:
                print("20 пакетов", time.monotonic()-start, flush=True)
        pred,_ = predict(model,x,c,neighbors,EARLY,A)
        ap=float(average_precision_score(y[EARLY:].numpy(),pred))
        if ap>best:
            best,epoch_best=ap,epoch
            state={key:v.detach().clone() for key,v in model.state_dict().items()}
            torch.save(dict(seed=seed,epoch=epoch,best_ap=ap,model_state_dict=state,
                            config=P,entity_types=entities,neighbor_seed=42),prefix.with_suffix(".pt"))
        hist.append(dict(epoch=epoch,inner_ap=ap,seed=seed))
        pd.DataFrame(hist).assign(selected=lambda t:t.epoch==epoch_best).to_csv(prefix.with_suffix(".csv"),index=False)
        tmp_state = prefix.with_suffix(".partial.pt")
        torch.save(dict(seed=seed, history=hist, best_state=state, best=float(best), chosen=epoch_best,
                        model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state()),tmp_state)
        tmp_state.replace(checkpoint)
        print(seed,epoch,round(ap,6),round(time.monotonic()-start,1),flush=True)
        if epoch-epoch_best>=P["patience"]:
            break
    model.load_state_dict(state)
    pred,_=predict(model,x,c,neighbors,EARLY,A)
    assert np.isclose(best,average_precision_score(y[EARLY:].numpy(),pred))
    scores,z=predict(model,x,c,neighbors,A,TOTAL)
    assert z.shape==(TOTAL-A,P["dimension"]) and np.isfinite(z).all()
    pd.DataFrame(dict(TransactionID=ids[TRAIN:],score=scores[TRAIN-A:])).to_parquet(prefix.with_suffix(".parquet"),index=False)
    tmp=prefix.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,ids=ids[A:],z=z)
    tmp.replace(prefix.with_suffix(".npz"))
    checkpoint.unlink(missing_ok=True)
    print("Готово",seed,epoch_best,best,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=parser.parse_args()
    torch.set_num_threads(1)
    neighbors, entities=build_history()
    arrays=inputs()
    for seed in args.seeds:
        assert seed in SEEDS
        if not (OUT/f"graph_{seed}.npz").exists():
            fit(seed,neighbors,entities,*arrays)
