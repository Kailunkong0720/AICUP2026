# Read-only source dataset; all generated files are written under D:\codextaiyang.
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HOTSPOT_AUG", "blur,shift")

import json, math, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

SOURCE_WORK = Path(__import__("os").path.join(__import__("codex_paths").AICUP, "work"))
OUT = Path(__import__("codex_paths").CODEX)
sys.path.insert(0, str(SOURCE_WORK))
import hotspot_cls as H
from mix_scores import pct_rank

EXP = OUT / "experiments" / "pv_supcon"
MODEL_DIR = OUT / "models" / "pv_supcon"
RESULT_DIR = OUT / "results"
LOG_DIR = OUT / "logs"
for p in (EXP, MODEL_DIR, RESULT_DIR, LOG_DIR): p.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 64
EPOCHS = 8
LR = 1e-4
TEMP = 0.10
SEEDS = [17]

class SupConPV(nn.Module):
    def __init__(self):
        super().__init__()
        base = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        n = base.classifier[2].in_features
        base.classifier[2] = nn.Linear(n, 128)
        self.encoder = base
        self.classifier = nn.Linear(128, 1)
    def forward(self, x):
        z = F.normalize(self.encoder(x), dim=1)
        return z, self.classifier(z).squeeze(1)

def supcon(z, y, temperature=TEMP):
    n = len(y)
    sim = (z @ z.T) / temperature
    eye = torch.eye(2*n, dtype=torch.bool, device=z.device)
    labels = torch.cat([y, y])
    pos = labels[:, None].eq(labels[None, :]) & ~eye
    logits = sim.masked_fill(eye, -1e4)
    logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    denom = pos.sum(1).clamp_min(1)
    return -((logp * pos).sum(1) / denom).mean()

@torch.no_grad()
def predict(model, X, batch=256):
    model.eval(); scores=[]; embeds=[]
    for start in range(0, len(X), batch):
        xb=torch.from_numpy(X[start:start+batch]).to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(DEVICE=="cuda")):
            z, logit=model(xb)
        scores.append(logit.float().cpu().numpy())
        embeds.append(z.float().cpu().numpy())
    return np.concatenate(scores), np.concatenate(embeds)

def metrics(y,s,img_ids):
    y=np.asarray(y).astype(int); s=np.asarray(s,float)
    order=np.argsort(-s); yy=y[order]; tp=np.cumsum(yy)
    f1=2*tp/np.maximum(np.arange(1,len(yy)+1)+y.sum(),1)
    cap={}
    ss=s.copy()
    for c in (1,2):
        v=ss.copy()
        for k in np.unique(img_ids):
            ix=np.flatnonzero(img_ids==k)
            if len(ix)>c: v[ix[np.argsort(-v[ix])[c:]]]=-np.inf
        o=np.argsort(-v); z=y[o]; t=np.cumsum(z)
        f=2*t/np.maximum(np.arange(1,len(z)+1)+y.sum(),1)
        cap[str(c)]=float(f.max())
    ranks=np.argsort(np.argsort(s))
    pos=y==1; n1=int(pos.sum()); n0=len(y)-n1
    auc=float((ranks[pos].sum()-n1*(n1-1)/2)/(n1*n0)) if n1 and n0 else float("nan")
    precision=tp/np.arange(1,len(tp)+1)
    ap=float((precision*yy).sum()/max(y.sum(),1))
    return {"auc":auc,"ap":ap,"f1_best":float(f1.max()),"f1_top_250":float(f1[min(249,len(f1)-1)]),"f1_cap1":cap["1"],"f1_cap2":cap["2"],"n":len(y),"positives":n1}

def baseline_scores(fold, Xv):
    names=[f"of{fold}_sw_lr1aug_s0", f"of{fold}_sw_lr1aug_s1", f"of{fold}_sw_cslr1_s0", f"of{fold}_sw_cslr1_s1"]
    pred=[]; used=[]
    for name in names:
        if (SOURCE_WORK/"runs"/f"hotspot_cls_{name}.pt").is_file():
            pred.append(H.predict(H.load_classifier(name), Xv)); used.append(name)
    if not pred: return None, used
    return np.mean([pct_rank(p) for p in pred],axis=0),used

def train_one(fold, seed, X, y, ids, fold_ids):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    val=np.isin(ids, fold_ids); tr=~val
    ti=np.flatnonzero(tr); vi=np.flatnonzero(val)
    pos=ti[y[ti]==1]; neg=ti[y[ti]==0]
    if not len(pos) or not len(neg): raise RuntimeError(f"invalid class counts fold {fold}")
    model=SupConPV().to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.05)
    steps=math.ceil(len(ti)/BATCH)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=LR,total_steps=EPOCHS*steps,pct_start=0.15)
    history=[]
    best_ap=-1; best_state=None
    print(f"fold={fold} seed={seed} train={len(ti)} (+{len(pos)}/-{len(neg)}) val={len(vi)} (+{int(y[vi].sum())})",flush=True)
    for ep in range(EPOCHS):
        model.train(); total=0.0
        # balanced, with-replacement batches give each class enough positives for contrastive pairs.
        for _ in range(steps):
            idx=np.concatenate([np.random.choice(pos,BATCH//2,replace=True),np.random.choice(neg,BATCH//2,replace=True)])
            np.random.shuffle(idx)
            x1=np.stack([H.augment(X[i]) for i in idx])
            x2=np.stack([H.augment(X[i]) for i in idx])
            xb=torch.from_numpy(np.concatenate([x1,x2])).to(DEVICE)
            yb=torch.from_numpy(y[idx].astype(np.float32)).to(DEVICE)
            yy=torch.cat([yb,yb])
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=(DEVICE=="cuda")):
                z,logit=model(xb)
                lc=supcon(z,yb)
                lb=F.binary_cross_entropy_with_logits(logit.float(),yy)
                loss=lc+0.35*lb
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
            opt.step(); sched.step(); total+=float(loss.detach())
        val_logit,_=predict(model,X[vi])
        met=metrics(y[vi],val_logit,ids[vi])
        row={"epoch":ep+1,"train_loss":total/steps,**met}
        history.append(row)
        print("  "+json.dumps(row,ensure_ascii=False),flush=True)
        if met["ap"]>best_ap:
            best_ap=met["ap"]
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    # Persist both final-epoch and AP-selected checkpoints, entirely on D:.
    stem=f"pv_supcon_f{fold}_s{seed}"
    torch.save(model.state_dict(),MODEL_DIR/f"{stem}_last.pt")
    if best_state is not None:
        torch.save(best_state,MODEL_DIR/f"{stem}_bestap.pt")
        model.load_state_dict(best_state)
    val_logit,_=predict(model,X[vi])
    base,used=baseline_scores(fold,X[vi])
    result={"fold":fold,"seed":seed,"best_epoch_by_ap":int(max(history,key=lambda x:x["ap"])["epoch"]),
            "history":history,"supcon_bestap":metrics(y[vi],val_logit,ids[vi]),"baseline_models":used}
    if base is not None:
        result["claude_best_ensemble_rank"] = metrics(y[vi],base,ids[vi])
        result["baseline_plus_supcon_rank"] = metrics(y[vi],(base+pct_rank(val_logit))/2,ids[vi])
    with open(RESULT_DIR/f"{stem}.json","w",encoding="utf-8") as f: json.dump(result,f,ensure_ascii=False,indent=2)
    del model; torch.cuda.empty_cache()
    return result

def main():
    print(f"source read-only: {SOURCE_WORK}; output: {OUT}; device: {DEVICE}; epochs={EPOCHS}; lr={LR}",flush=True)
    X,y,ids=H.load_dataset()
    foldmap=json.load(open(SOURCE_WORK/"folds.json",encoding="utf-8"))
    results=[]
    for fold in ("0","1","2"):
        for seed in SEEDS: results.append(train_one(fold,seed,X,y,ids,foldmap[fold]))
    summary={"config":{"method":"supervised contrastive representation + auxiliary BCE","backbone":"ConvNeXt-Tiny ImageNet1K_V1","batch":BATCH,"epochs":EPOCHS,"lr":LR,"temperature":TEMP,"seed":SEEDS,"split":"existing group-aware folds 0/1/2"},"folds":results}
    with open(RESULT_DIR/"pv_supcon_summary.json","w",encoding="utf-8") as f: json.dump(summary,f,ensure_ascii=False,indent=2)
    for k in ("supcon_bestap","claude_best_ensemble_rank","baseline_plus_supcon_rank"):
        vals=[r[k] for r in results if k in r]
        if vals:
            keys=("auc","ap","f1_best","f1_top_250","f1_cap1","f1_cap2")
            print(k+": "+json.dumps({m:round(float(np.mean([v[m] for v in vals])),5) for m in keys},ensure_ascii=False),flush=True)
    print(f"summary -> {RESULT_DIR/'pv_supcon_summary.json'}",flush=True)

if __name__=="__main__": main()
