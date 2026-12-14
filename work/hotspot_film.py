# -*- coding: utf-8 -*-
"""Group-held-out hotspot MIL with image-level FiLM conditioning."""
import os,sys,json,random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18,ResNet18_Weights
import hotspot_cls as H

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
TAU=.35

def scene_descriptors(X,ids):
    # Robust scene-level exposure/thermal-distribution summaries from panel crops.
    # These statistics are computed identically at train and inference time.
    out=np.zeros((len(ids),8),np.float32)
    for sid in np.unique(ids):
        ix=np.flatnonzero(ids==sid); z=X[ix,0].reshape(-1); raw=X[ix,2].reshape(-1)
        q=np.quantile(z,[.1,.5,.9,.99])
        v=np.array([np.median(raw),np.std(raw),*q],np.float32)
        v[0]/=255.; v[1]/=255.
        # fraction of panel pixels in the upper relative-temperature tail
        v=np.r_[v, np.mean(z>1.0), np.mean(z>2.0)].astype(np.float32)
        out[ix]=v
    return out

class FiLMMIL(nn.Module):
    def __init__(self,nd=8):
        super().__init__(); b=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.features=nn.Sequential(*list(b.children())[:-3])
        self.condition=nn.Sequential(nn.Linear(nd,64),nn.GELU(),nn.Linear(64,512))
        nn.init.zeros_(self.condition[-1].weight);nn.init.zeros_(self.condition[-1].bias)
        self.head=nn.Sequential(nn.Conv2d(256,64,1),nn.GELU(),nn.Conv2d(64,1,1))
    def forward(self,x,d):
        f=self.features(x); ab=self.condition(d); a,b=ab.chunk(2,1)
        f=f*(1+a[:,:,None,None])+b[:,:,None,None]
        z=self.head(f).flatten(1)
        return TAU*(torch.logsumexp(z/TAU,1)-np.log(z.shape[1]))

@torch.no_grad()
def predict(m,X,D,bs=128):
    m.eval();o=[]
    for i in range(0,len(X),bs):
        o.append(torch.sigmoid(m(torch.from_numpy(X[i:i+bs]).to(DEVICE),torch.from_numpy(D[i:i+bs]).to(DEVICE))).cpu().numpy())
    return np.concatenate(o)

def run(fold,seed=17,epochs=14,lr=1e-4,name=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    X,y,ids=H.load_dataset();D=scene_descriptors(X,ids)
    va=np.isin(ids,json.load(open(os.path.join(H.HERE,"folds.json"),encoding="utf-8"))[str(fold)]);tr=~va
    print(f"fold={fold} seed={seed} train={tr.sum()} pos={y[tr].sum()} val={va.sum()} pos={y[va].sum()} device={DEVICE}",flush=True)
    m=FiLMMIL().to(DEVICE);pw=torch.tensor([(y[tr]==0).sum()/max((y[tr]==1).sum(),1)/4],device=DEVICE,dtype=torch.float32)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.02)
    nstep=int(epochs*((int(tr.sum())+127)//128));sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=nstep,pct_start=.2)
    idx=np.where(tr)[0];w=np.where(y[idx]==1,8.,1.);w/=w.sum();best=-1;best_sd=None;stale=0
    for ep in range(epochs):
        m.train();order=np.random.choice(idx,size=len(idx),replace=True,p=w);ls=0
        for st in range(0,len(order),128):
            ii=order[st:st+128];xb=torch.from_numpy(np.stack([H.augment(X[j]) for j in ii])).to(DEVICE);db=torch.from_numpy(D[ii]).to(DEVICE);yb=torch.from_numpy(y[ii].astype(np.float32)).to(DEVICE)
            loss=F.binary_cross_entropy_with_logits(m(xb,db),yb,pos_weight=pw)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step();sch.step();ls+=loss.item()*len(ii)
        pv=predict(m,X[va],D[va]);av=H.auc(y[va],pv);print(f"epoch={ep+1:02d} train_loss={ls/len(order):.5f} val_auc={av:.5f}",flush=True)
        if av>best+1e-5:best=av;best_sd={k:v.detach().cpu().clone() for k,v in m.state_dict().items()};stale=0
        else:stale+=1
        if stale>=4 and ep>=5:print("early_stop",flush=True);break
    m.load_state_dict(best_sd);p=predict(m,X[va],D[va]);out=os.path.join(H.HERE,"runs",name or f"film_of{fold}_s{seed}")
    torch.save(m.state_dict(),out+".pt");np.savez_compressed(out+"_oof.npz",p=p,y=y[va],ids=ids[va],d=D[va])
    json.dump({"fold":fold,"seed":seed,"epochs":ep+1,"best_val_auc":best,"n_val":int(va.sum()),"n_pos":int(y[va].sum()),"tau":TAU,"lr":lr,"wd":.02,"conditioning":"per-scene robust IR crop stats; zero-initialized FiLM"},open(out+".json","w",encoding="utf-8"),indent=2)
    print(f"saved={out} best_val_auc={best:.5f}",flush=True)

if __name__=="__main__":
    a=dict(v.split("=",1) for v in sys.argv[1:]);run(int(a["fold"]),int(a.get("seed",17)),int(a.get("epochs",14)),float(a.get("lr",1e-4)),a.get("name"))
