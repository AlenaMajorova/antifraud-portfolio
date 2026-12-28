"""Независимые повторения Temporal GraphSAGE этапа 05 на всей обучающей выборке."""
import argparse
import json
import time
import random
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score
from repeat_graph import ROOT, OUT, SEEDS, PLAN, TRAIN, DEV, TOTAL, TemporalGraphSAGE

MODELS = ROOT/"05-graphsage"
TEST = ROOT/"повторная_оценка/тест"


def data(ckpt):
    prep = joblib.load(MODELS/"preprocessor.joblib")
    num,cat = ckpt["num_cols"],ckpt["cat_cols"]
    df = pd.read_parquet(ROOT/PLAN["source"], columns=num+cat+["TransactionID","TransactionDT","split","isFraud"])
    assert len(df)==TOTAL and df.TransactionID.is_unique and df.TransactionDT.is_monotonic_increasing
    assert df.split.iloc[:TRAIN].eq('train').all() and df.split.iloc[TRAIN:DEV].eq("val").all()
    assert df.split.iloc[DEV:].eq("test").all() and prep['scaler'].n_samples_seen_==TRAIN
    ids = df.TransactionID.to_numpy(copy=True)
    times = df.TransactionDT.to_numpy()
    history = np.concatenate((np.load(MODELS/"neighbor_indices.npy"),
                             np.load(TEST/"graphsage_test_neighbors.npy"))).astype(np.int32,copy=False)
    assert history.shape==(TOTAL,3,15) and history.max()<TRAIN and history.min()>=-1
    for k in range(0,TOTAL,10000):
        h = history[k:k+10000]
        assert ((h < 0) | (times[h] < times[k:k+len(h),None,None])).all()
    x = np.empty((TOTAL,len(num)),np.float32)
    medians = np.asarray(prep['medians'])
    for j,col in enumerate(num):
        x[:,j]=df[col].to_numpy(dtype=np.float32)
        x[~np.isfinite(x[:,j]),j]=medians[j]
    for start in range(0,TOTAL,50000):
        x[start:start+50000] = prep['scaler'].transform(x[start:start+50000])
    c = np.empty((TOTAL,len(cat)),np.int64)
    for j,col in enumerate(cat):
        raw = df[col].astype("string")
        c[:,j] = raw.map(prep['category_maps'][col]).fillna(1).mask(raw.isna(),0)
    assert np.isfinite(x).all() and not (c[:TRAIN]==1).any()
    y = df.isFraud.iloc[:DEV].to_numpy(dtype=np.float32,copy=True)
    return torch.from_numpy(x),torch.from_numpy(c),torch.from_numpy(history),torch.from_numpy(y),ids


def create_model(ckpt):
    conf = ckpt['config']
    return TemporalGraphSAGE(len(ckpt["num_cols"]),ckpt['cat_cardinalities'],ckpt['cat_emb_dims'],
                ckpt['entity_types'],conf['hidden_dim'],conf['dropout'],conf['unknown_dropout'])


@torch.inference_mode()
def predict(model,x,c,history,start,end):
    # При выключенном dropout кодируем каждую историческую транзакцию один раз.
    model.eval()
    v = torch.cat([model.transaction_encoder(x[k:k+2048],c[k:k+2048]) for k in range(0,TRAIN,2048)])
    pred = []
    for k in range(start,end,1024):
        sl = slice(k,min(k+1024,end))
        part = [model.transaction_encoder(x[sl],c[sl])]
        for j,entity in enumerate(model.entity_types):
            neighbors = history[sl,j]
            mask = (neighbors>=0).unsqueeze(-1)
            count = mask.sum(1)
            pooled = (v[neighbors.clamp_min(0)]*mask).sum(1)/count.clamp_min(1)
            part.append(model.entity_encoders[entity](pooled)*(count>0))
        z = model.fusion(torch.cat(part,1))
        pred.append(model.classifier(z).flatten().sigmoid().numpy())
    return np.concatenate(pred)


def fit(ckpt,seed,x,c,h,y,ids):
    prefix=OUT/f"full_graph_{seed}"
    cfg=dict(ckpt['config'],seed=seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model=create_model(ckpt)
    pos=int(y[:TRAIN].sum())
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(((TRAIN-pos)/pos)**0.5))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    best,chosen,hist=-1,0,[]
    # Возобновление с последней полной эпохи в том же окружении.
    checkpoint = prefix.with_suffix(".resume.pt")
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["seed"] == seed
        hist, state = saved["history"], saved["best_state"]
        best, chosen = saved["best"], saved["chosen"]
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        del saved
        print("Восстановлено эпох", len(hist), flush=True)
    for epoch in range(len(hist)+1,cfg["max_epochs"]+1):
        if len(hist)-chosen>=cfg['patience']:
            break
        tic=time.monotonic()
        model.train()
        for idx in torch.randperm(TRAIN).split(cfg['batch_size']):
            opt.zero_grad(set_to_none=True)
            logits=model(idx,x,c,h)
            loss(logits,y[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
        p=predict(model,x,c,h,TRAIN,DEV)
        ap=float(average_precision_score(y[TRAIN:],p))
        if ap>best:
            best,chosen=ap,epoch
            state={k:v.detach().clone() for k,v in model.state_dict().items()}
            torch.save(dict(model_state_dict=state,config=cfg,best_epoch=epoch,best_ap=ap),prefix.with_suffix(".pt"))
        hist.append(dict(iteration=epoch,val_ap=ap,seed=seed))
        pd.DataFrame(hist).assign(selected=lambda r:r.iteration==chosen).to_csv(prefix.with_suffix(".csv"),index=False)
        tmp_state = prefix.with_suffix(".partial.pt")
        torch.save(dict(seed=seed, history=hist, best_state=state, best=float(best), chosen=chosen,
                        model=model.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state()),tmp_state)
        tmp_state.replace(checkpoint)
        print(seed,epoch,round(ap,6),round(time.monotonic()-tic,1),flush=True)
        if epoch-chosen>=cfg['patience']:
            break
    model.load_state_dict(state)
    scores=predict(model,x,c,h,TRAIN,TOTAL)
    assert abs(average_precision_score(y[TRAIN:],scores[:DEV-TRAIN])-best)<1e-6
    assert np.isfinite(scores).all()
    target = prefix.with_suffix(".parquet")
    temporary = target.with_suffix(".partial.parquet")
    pd.DataFrame(dict(TransactionID=ids[TRAIN:],score=scores)).to_parquet(temporary,index=False)
    temporary.replace(target)
    checkpoint.unlink(missing_ok=True)
    print('Готово',seed,chosen,best,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=parser.parse_args()
    ckpt=torch.load(MODELS/'graphsage_tuned_best.pt',map_location="cpu",weights_only=False)
    arrays=data(ckpt)
    x,c,h,y,ids=arrays
    check=create_model(ckpt)
    check.load_state_dict(ckpt['model_state_dict'])
    check.eval()
    with torch.inference_mode():
        fast=predict(check,x,c,h,TRAIN,TRAIN+1024)
        original=check(torch.arange(TRAIN,TRAIN+1024),x,c,h).sigmoid().numpy()
        np.testing.assert_allclose(fast,original,rtol=1e-5,atol=2e-5)
    print('Сверка сети пройдена',flush=True)
    for seed in args.seeds:
        assert seed in SEEDS
        if not (OUT/f'full_graph_{seed}.parquet').is_file():
            fit(ckpt,seed,*arrays)
