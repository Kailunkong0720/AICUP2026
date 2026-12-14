"""Paired, image-group bootstrap comparing FiLM-MIL against MIL."""
import os,json,sys
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
ROOT=os.path.join(os.path.dirname(__file__),"runs")
def metrics(y,p,w=None):
    if w is None:w=np.ones(len(y),dtype=np.float64)
    auc=roc_auc_score(y,p,sample_weight=w);ap=average_precision_score(y,p,sample_weight=w)
    k=max(1,int(round(.034*w.sum())));order=np.argsort(-p);cw=np.cumsum(w[order]);n=np.searchsorted(cw,k,side='left')+1;ix=order[:n]
    prec=float(np.sum(w[ix]*y[ix])/np.sum(w[ix]));rec=float(np.sum(w[ix]*y[ix])/max(1,np.sum(w*y)))
    return np.array([auc,ap,prec,rec])
def run(B=500,kind='film'):
    rng=np.random.default_rng(20261126)
    for fold in (range(3) if kind=='film' else range(2)):
        rows=[]
        for seed in (17,42):
            a=np.load(os.path.join(ROOT,f"mil_of{fold}_s{seed}_oof.npz"))
            if kind=='film': tag=f"film_of{fold}_s{seed}"
            elif kind=='wd': tag=f"mil_wd05_of{fold}_s{seed}"
            elif kind=='lr5e5': tag=f"mil_lr5e5_of{fold}_s{seed}"
            elif kind=='tau02': tag=f"mil_tau02_of{fold}_s{seed}"
            elif kind=='tau06': tag=f"mil_tau06_of{fold}_s{seed}"
            elif kind=='do02': tag=f"mil_do02_of{fold}_s{seed}"
            elif kind=='lr2e4': tag=f"mil_lr2e4_of{fold}_s{seed}"
            else: tag=f"mil_{kind}_of{fold}_s{seed}"
            b=np.load(os.path.join(ROOT,f"{tag}_oof.npz"))
            assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['y'],b['y'])
            rows.append((a['ids'],a['y'],a['p'],b['p']))
        ids=np.unique(rows[0][0]); deltas=[]
        for _,y,pm,pf in rows: deltas.append(metrics(y,pf)-metrics(y,pm))
        point=np.mean(deltas,axis=0)
        boots=[]
        for _ in range(B):
            sampled=rng.choice(ids,size=len(ids),replace=True);ug,cnt=np.unique(sampled,return_counts=True);mp=dict(zip(ug,cnt))
            ds=[]
            for rid,y,pm,pf in rows:
                w=np.fromiter((mp.get(g,0) for g in rid),dtype=np.float64,count=len(rid))
                if np.sum(w*y)==0 or np.sum(w*(1-y))==0: continue
                ds.append(metrics(y,pf,w)-metrics(y,pm,w))
            if ds: boots.append(np.mean(ds,axis=0))
        ci=np.quantile(np.asarray(boots),[.025,.975],axis=0)
        print(f"fold={fold} images={len(ids)} pos={int(rows[0][1].sum())} mean_seed_delta AUC/AP/P@3.4%/R@3.4%="+
              ",".join(f"{x:+.5f}" for x in point)+" 95%group_boot_CI="+";".join(f"[{lo:+.5f},{hi:+.5f}]" for lo,hi in zip(*ci)),flush=True)
if __name__=='__main__':run(kind=sys.argv[1] if len(sys.argv)>1 else 'film')
