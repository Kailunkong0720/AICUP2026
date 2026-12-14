# -*- coding: utf-8 -*-
"""Group-held-out weakly localized hotspot classifier (multi-instance learning).

Each annotated panel is a bag of spatial feature cells. A smooth max over the
cell logits implements the panel label while preserving local evidence.
This is a reproducible experiment; it never edits test labels or boxes.
"""
import os, sys, json, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
import hotspot_cls as H

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TAU = 0.35

class MILNet(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(base.children())[:-3]) # through layer3: 4x6 map
        self.head = nn.Sequential(nn.Conv2d(256, 64, 1), nn.GELU(), nn.Dropout2d(dropout), nn.Conv2d(64, 1, 1))

    def forward(self, x):
        z = self.head(self.features(x)).flatten(1)
        return TAU * (torch.logsumexp(z / TAU, dim=1) - np.log(z.shape[1]))

@torch.no_grad()
def predict(model, X, bs=128):
    model.eval(); out=[]
    for i in range(0, len(X), bs):
        xb=torch.from_numpy(X[i:i+bs]).to(DEVICE)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)

def run(fold, seed=0, epochs=14, lr=1e-4, name=None, wd=.02, oversample=8., tau=.35, dropout=0.):
    global TAU
    TAU=float(tau)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    X,y,ids=H.load_dataset()
    ids_fold=json.load(open(os.path.join(H.HERE,"folds.json"),encoding="utf-8"))[str(fold)]
    va=np.isin(ids, ids_fold); tr=~va
    print(f"fold={fold} seed={seed} train={tr.sum()} pos={y[tr].sum()} val={va.sum()} pos={y[va].sum()} device={DEVICE}",flush=True)
    model=MILNet(dropout).to(DEVICE)
    posw=torch.tensor([(y[tr]==0).sum()/max((y[tr]==1).sum(),1)/4],device=DEVICE,dtype=torch.float32)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    nstep=int(epochs*((int(tr.sum())+127)//128))
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=nstep,pct_start=.2)
    tr_idx=np.where(tr)[0]; weights=np.where(y[tr_idx]==1,oversample,1.0); weights=weights/weights.sum()
    best_auc=-1; best_sd=None; stale=0
    for ep in range(epochs):
        model.train(); order=np.random.choice(tr_idx,size=len(tr_idx),replace=True,p=weights); loss_sum=0
        for st in range(0,len(order),128):
            ix=order[st:st+128]
            xb=torch.from_numpy(np.stack([H.augment(X[j]) for j in ix])).to(DEVICE)
            yb=torch.from_numpy(y[ix].astype(np.float32)).to(DEVICE)
            loss=F.binary_cross_entropy_with_logits(model(xb),yb,pos_weight=posw)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.0);opt.step();sched.step()
            loss_sum+=loss.item()*len(ix)
        pv=predict(model,X[va]); av=H.auc(y[va],pv)
        print(f"epoch={ep+1:02d} train_loss={loss_sum/len(order):.5f} val_auc={av:.5f}",flush=True)
        if av>best_auc+1e-5:
            best_auc=av; best_sd={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
        else: stale+=1
        if stale>=4 and ep>=5:
            print("early_stop",flush=True);break
    model.load_state_dict(best_sd); p=predict(model,X[va])
    out=os.path.join(H.HERE,"runs",name or f"mil_of{fold}_s{seed}")
    torch.save(model.state_dict(),out+".pt")
    np.savez_compressed(out+"_oof.npz",p=p,y=y[va],ids=ids[va])
    with open(out+".json","w",encoding="utf-8") as f: json.dump({"fold":fold,"seed":seed,"epochs":ep+1,"best_val_auc":best_auc,"n_val":int(va.sum()),"n_pos":int(y[va].sum()),"tau":TAU,"lr":lr,"wd":wd,"oversample":oversample,"dropout":dropout},f,indent=2)
    print(f"saved={out} best_val_auc={best_auc:.5f}",flush=True)

if __name__=="__main__":
    a=dict(v.split("=",1) for v in sys.argv[1:])
    run(int(a["fold"]),int(a.get("seed",0)),int(a.get("epochs",14)),float(a.get("lr",1e-4)),a.get("name"),float(a.get("wd",.02)),float(a.get("oversample",8.)),float(a.get("tau",.35)),float(a.get("dropout",0.)))
