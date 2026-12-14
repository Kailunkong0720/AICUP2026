# -*- coding: utf-8 -*-
"""Export frozen AICUP known-label transfer predictions for paired group audit."""
import os, sys, numpy as np, torch, timm
import conan_pvpanel_train as T
from conan_pv_supcon import Projector, embed, knn_scores

def main(seed=0):
    data=os.environ.get("CONAN_PV_DATA",T.DATA);res=os.environ.get("CONAN_PV_RESULTS",os.path.join(T.BASE,"results"));tag="conan_pv_supcon_s%d"%seed
    z=np.load(os.path.join(data,"conan_pv_crops.npz"),allow_pickle=True);X=z["X"];y=z["y"].astype(np.int64);val=z["val"].astype(bool)
    ev=np.load(os.path.join(data,"conan_aicup_eval.npz"),allow_pickle=True);Xc=ev["Xc"];yc=ev["y"].astype(np.int64);gf=ev["gfold"].astype(np.int64);acq=ev["grp"].astype(str) if "grp" in ev.files else gf.astype(str)
    ck=torch.load(os.path.join(res,tag+".pt"),map_location="cpu",weights_only=True)
    model=timm.create_model(T.ARCH,pretrained=False,num_classes=0).cuda();projector=Projector(model.num_features).cuda()
    model.load_state_dict(ck["model"]);projector.load_state_dict(ck["projector"])
    tr=np.where(~val)[0];ref=embed(model,projector,X[tr]);query=embed(model,projector,Xc);pred=knn_scores(ref,y[tr],query,int(ck["best_k"]))
    np.savez_compressed(os.path.join(res,tag+"_aicup_eval.npz"),pred=pred,label=yc,fold=gf,group=acq)
    print("saved",tag,"k",ck["best_k"],"AICUP panels",len(yc),"folds",[(int(f),int((gf==f).sum()),int(yc[gf==f].sum())) for f in np.unique(gf)],flush=True)

if __name__=="__main__":main(int(sys.argv[1]) if len(sys.argv)>1 else 0)
