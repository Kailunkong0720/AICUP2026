# -*- coding: utf-8 -*-
"""Matched BCE control for conan_pv_supcon.py (same group batches/views/steps)."""
import json, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import conan_pvpanel_train as T
import conan_pv_supcon as S

@torch.no_grad()
def predict(model, head, X, batch=192):
    model.eval(); head.eval(); out=[]
    for i in range(0,len(X),batch):
        x=torch.from_numpy(np.asarray(X[i:i+batch],np.float32)).cuda()
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            out.append(torch.sigmoid(head(model(x).float()).squeeze(1)).float().cpu().numpy())
    return np.concatenate(out)

def main(seed=0, epochs=6, steps=700):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    data=os.environ.get("CONAN_PV_DATA",T.DATA)
    z=np.load(os.path.join(data,"conan_pv_crops.npz"),allow_pickle=True)
    X=z["X"]; y=z["y"].astype(np.int64); groups=z["grp"].astype(str); val=z["val"].astype(bool)
    ev=np.load(os.path.join(data,"conan_aicup_eval.npz"),allow_pickle=True)
    Xc,yc,gf=ev["Xc"],ev["y"].astype(np.int64),ev["gfold"].astype(np.int64)
    acq=ev["grp"].astype(str) if "grp" in ev.files else gf.astype(str)
    tr=np.where(~val)[0]; va=np.where(val)[0]; by=S._grouped_indices(y,groups,tr); rng=np.random.default_rng(seed)
    print("BCE matched control seed=%d train=%d/%d val=%d/%d, 2 views, %d steps/epoch"%(seed,len(tr),int(y[tr].sum()),len(va),int(y[va].sum()),steps),flush=True)
    model=timm.create_model(T.ARCH,pretrained=True,num_classes=0).cuda()
    head=nn.Linear(model.num_features,1).cuda()
    opt=torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=5e-5,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs*steps)
    hist=[];best=-1.;best_state=None
    for ep in range(epochs):
        model.train();head.train();tot=0.;t0=time.time()
        for _ in range(steps):
            ix=S._batch_indices(by,rng); views=[]
            for j in ix:
                raw=np.array(X[j],np.float32)
                views.extend([T.augment_view(raw.copy()),T.augment_view(raw.copy())])
            xb=torch.from_numpy(np.stack(views)).cuda()
            yb=torch.from_numpy(np.repeat(y[ix],2).astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                logits=head(model(xb).float()).squeeze(1).float()
            loss=F.binary_cross_entropy_with_logits(logits,yb)
            loss.backward();torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),2.)
            opt.step();sched.step();tot+=float(loss.detach())
        pv=predict(model,head,X[va]);row={"epoch":ep+1,"loss":tot/steps,"pv_auc":T.auc(y[va],pv),"pv_ap":T.ap(y[va],pv),"sec":time.time()-t0}
        pc=predict(model,head,Xc);row["aicup"]={}
        for f in (-1,0,1,2):
            m=gf==f
            if m.any():row["aicup"][str(f)]=[T.auc(yc[m],pc[m]),T.ap(yc[m],pc[m]),int(m.sum()),int(yc[m].sum())]
        print("epoch %d loss %.4f PV %.4f/%.4f AICUP %s (%.0fs)"%(ep+1,row["loss"],row["pv_auc"],row["pv_ap"],row["aicup"],row["sec"]),flush=True)
        hist.append(row)
        if row["pv_ap"]>best:
            best=row["pv_ap"];best_state=({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},{k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
    model.load_state_dict(best_state[0]);head.load_state_dict(best_state[1]);pc=predict(model,head,Xc)
    res=os.environ.get("CONAN_PV_RESULTS",os.path.join(T.BASE,"results"));os.makedirs(res,exist_ok=True)
    tag="bce_control_s%d"%seed
    np.savez_compressed(os.path.join(res,tag+"_aicup_eval.npz"),pred=pc,label=yc,fold=gf,group=acq)
    torch.save({"model":best_state[0],"head":best_state[1],"seed":seed,"best_pv_val_ap":best},os.path.join(res,tag+".pt"))
    with open(os.path.join(res,tag+"_history.json"),"w",encoding="utf-8") as f:json.dump(hist,f,indent=2)
    print("saved %s; best PV heldout AP %.4f"%(tag,best),flush=True)

if __name__=="__main__":
    a=dict(x.split("=",1) for x in sys.argv[1:]);main(int(a.get("seed",0)),int(a.get("epochs",6)),int(a.get("steps",700)))
