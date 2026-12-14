# -*- coding: utf-8 -*-
"""Stage 2: group-held-out panel MIL transfer from PV-HSD detector features.

A frozen external YOLO11m local-hotspot feature extractor feeds a tiny
smooth-max multiple-instance head. AICUP supervision is panel-level only.
No hidden/test labels are used; group folds remain intact.
"""
from __future__ import annotations
import json, pathlib, sys, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

ROOT=pathlib.Path(__file__).resolve().parents[2]
WORK=ROOT/"work"
OUT=WORK/"pvhsd_hotspot_model"/"mil_transfer"
WEIGHTS=pathlib.Path((lambda q: (__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), __import__("ext_path").dev(q))[1])(r"D:\AICUP_ext\PV-HSD-2025\runs\pvhsd_local_hotspot_yolo11m_1024_group20_aug1\weights\best.pt"))
sys.path.insert(0,str(WORK))
import hotspot_cls as H
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED=27112026
TAU=0.35

def auc(y,s):
    y=np.asarray(y,bool); s=np.asarray(s,np.float64); n1=int(y.sum()); n0=len(y)-n1
    if not n1 or not n0:return float("nan")
    order=np.argsort(s,kind="mergesort"); ranks=np.empty(len(s),np.float64); ranks[order]=np.arange(1,len(s)+1)
    u,inv,cnt=np.unique(s,return_inverse=True,return_counts=True); ranks=(np.bincount(inv,weights=ranks)/cnt)[inv]
    return float((ranks[y].sum()-n1*(n1+1)/2)/(n1*n0))
def ap(y,s):
    y=np.asarray(y,bool); s=np.asarray(s,np.float64); n=int(y.sum())
    if not n:return float("nan")
    ix=np.argsort(-s,kind="mergesort"); yy=y[ix]; tp=np.cumsum(yy); return float((tp/(np.arange(len(yy))+1)*yy).sum()/n)

class SmoothMIL(nn.Module):
    def __init__(self):
        super().__init__(); self.head=nn.Sequential(nn.Conv2d(512,64,1),nn.GELU(),nn.Dropout2d(.15),nn.Conv2d(64,1,1))
    def forward(self,x):
        z=self.head(x).flatten(1)
        return TAU*(torch.logsumexp(z/TAU,dim=1)-np.log(z.shape[1]))

@torch.no_grad()
def extract_features(X):
    OUT.mkdir(parents=True,exist_ok=True)
    cache=OUT/"aicup_panel_pvhsd_features_f16.npy"
    if cache.exists():
        a=np.load(cache,mmap_mode="r")
        if len(a)==len(X): return a
        cache.unlink()
    yolo=YOLO(str(WEIGHTS)); detector=yolo.model.to(DEVICE).eval()
    for p in detector.parameters():p.requires_grad_(False)
    captured=[]
    hook=detector.model[4].register_forward_hook(lambda _m,_i,o:captured.append(o.detach()))
    dummy=torch.zeros(2,3,96,64,device=DEVICE); detector(dummy); shape=tuple(captured[-1].shape[1:]);captured.clear()
    mm=np.lib.format.open_memmap(cache,mode="w+",dtype=np.float16,shape=(len(X),*shape))
    for s in range(0,len(X),24):
        # The external detector also saw grayscale AICUP frames in transfer probe.
        # Repeat the normalized gray crop over RGB channels to preserve that input domain.
        xb=torch.from_numpy(X[s:s+24,2:3]).to(DEVICE).repeat(1,3,1,1)
        captured.clear(); detector(xb); f=captured[-1]
        mm[s:s+len(xb)]=f.float().cpu().numpy().astype(np.float16)
        if (s//24+1)%40==0:print(f"feature batches {min(s+24,len(X))}/{len(X)}",flush=True)
    mm.flush();hook.remove();del detector,yolo,captured
    return np.load(cache,mmap_mode="r")

@torch.no_grad()
def predict(head,Fx,idx):
    head.eval();scores=[]
    for s in range(0,len(idx),256):
        x=torch.from_numpy(np.array(Fx[idx[s:s+256]],copy=True)).to(DEVICE,dtype=torch.float32)
        scores.extend(torch.sigmoid(head(x)).cpu().numpy().tolist())
    return np.asarray(scores,np.float32)

def train_fold(fold,Fx,y,ids,folds):
    seed=SEED+int(fold);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    va=np.isin(ids,folds[str(fold)]);tr=~va
    if not y[va].any() or y[va].all():return None
    pos=np.where(tr & (y==1))[0];neg=np.where(tr & (y==0))[0]
    head=SmoothMIL().to(DEVICE);opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=.02)
    best=-1;best_sd=None;stale=0;best_ep=0;history=[]
    for ep in range(40):
        head.train(); order=np.r_[np.random.choice(pos,768,replace=True),np.random.choice(neg,2304,replace=False)];np.random.shuffle(order)
        loss_sum=0.
        for s in range(0,len(order),128):
            ix=order[s:s+128];x=torch.from_numpy(np.array(Fx[ix],copy=True)).to(DEVICE,dtype=torch.float32);t=torch.from_numpy(y[ix].astype(np.float32)).to(DEVICE)
            loss=F.binary_cross_entropy_with_logits(head(x),t)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(head.parameters(),2.0);opt.step();loss_sum+=float(loss.item())
        pv=predict(head,Fx,np.where(va)[0]);av=auc(y[va],pv);pvap=ap(y[va],pv)
        history.append({"epoch":ep+1,"train_loss":loss_sum/max(1,(len(order)+127)//128),"val_auc":av,"val_ap":pvap})
        print(f"fold={fold} epoch={ep+1:02d} loss={history[-1]['train_loss']:.4f} val_auc={av:.4f} val_ap={pvap:.4f}",flush=True)
        if av>best+1e-4:
            best=av;best_ep=ep+1;best_sd={k:v.detach().cpu().clone() for k,v in head.state_dict().items()};stale=0
        else:stale+=1
        if stale>=8:
            print(f"fold={fold} early_stop best_epoch={best_ep}",flush=True);break
    head.load_state_dict(best_sd);scores=predict(head,Fx,np.where(va)[0])
    np.savez_compressed(OUT/f"fold{fold}_oof.npz",idx=np.where(va)[0],y=y[va],ids=ids[va],scores=scores)
    torch.save(head.state_dict(),OUT/f"fold{fold}_head.pt")
    return {"fold":int(fold),"n":int(va.sum()),"positive":int(y[va].sum()),"best_epoch":best_ep,"best_auc":best,"best_ap":ap(y[va],scores),"history":history}

def main():
    if DEVICE.type!="cuda":raise RuntimeError("RTX GPU unavailable; aborting rather than silently running another device")
    torch.set_num_threads(6)
    X,y,ids=H.load_dataset();Fx=extract_features(X)
    folds=json.loads((WORK/"folds.json").read_text(encoding="utf-8"))
    results=[]
    for fold in (0,1,2):
        r=train_fold(fold,Fx,y,ids,folds)
        if r:results.append(r)
    summary={"method":"frozen PV-HSD YOLO11m layer4 features + low-capacity smooth-max panel MIL","seed":SEED,"fold_metrics":[{k:v for k,v in r.items() if k!="history"} for r in results],"fold3_negative_only":True,"features":str(OUT/"aicup_panel_pvhsd_features_f16.npy"),"weights":str(WEIGHTS)}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (OUT/"training_history.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
