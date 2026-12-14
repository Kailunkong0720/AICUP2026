from __future__ import annotations
import json, os, sys
from pathlib import Path
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
os.environ.setdefault('HF_HUB_OFFLINE','1')
import numpy as np
import torch
SOURCE=Path(__import__("codex_paths").AICUP); WORK=SOURCE/'work'; OUT=Path(__import__("codex_paths").CODEX)
RESULTS=OUT/'results'; BASE_CACHE=OUT/'cache'/'pv_color_panel_views_v1.npz'
RATE=900/16377; PROTECT_SHARE=790/900; POOL_SHARE=1400/16377
sys.path.insert(0,str(WORK)); import hotspot_cls as H

def rank01(x):
    x=np.asarray(x,dtype=np.float64)
    return np.argsort(np.argsort(x,kind='stable'),kind='stable')/max(len(x)-1,1)

def predict(m,X,batch=384):
    m.eval(); out=[]
    with torch.no_grad():
        for start in range(0,len(X),batch):
            xb=torch.from_numpy(np.asarray(X[start:start+batch],dtype=np.float32)).cuda()
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16): logits=m(xb).squeeze(1)
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0,dtype=np.float32)

def tp_at(y,s,k):
    ix=np.argsort(-s,kind='stable')[:k]
    return int(np.asarray(y,dtype=np.uint8)[ix].sum())

def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    base=np.load(BASE_CACHE,allow_pickle=False); X0,y,ids=base['X_color'],base['y'],base['ids'].astype(str)
    foldmap=json.loads((WORK/'folds.json').read_text(encoding='utf-8'))
    alphas=(0.1,0.2,0.25,0.3,0.4,0.5)
    rows=[]; pooled={a:{'tp':0,'quota':0} for a in alphas}; base_tp=base_quota=0; pooled_y=[]; pooled_base=[]; pooled_ctx=[]
    tags=('sw_lr1aug','sw_cslr1','sw_lr1augc','sw_lr1augz','sw_lr1augs')
    for fold in ('0','1','2'):
        f=np.load(RESULTS/f'pv_palette_context_dg_f{fold}_s23_oof_scores.npz',allow_pickle=False)
        fy=f['y'].astype(np.uint8); fids=f['ids'].astype(str); ctx=f['context_score'].astype(np.float64)
        mask=np.isin(ids,foldmap[fold]);
        if not np.array_equal(fids,ids[mask]) or not np.array_equal(fy,y[mask]): raise RuntimeError(f'OOF alignment error fold {fold}')
        baseline_models=[]; names=[]
        H.set_crop(64,96); H.set_margin(0)
        for tag in tags:
            for seed in (0,1):
                name=f'of{fold}_{tag}_s{seed}'; model_path=WORK/'runs'/f'hotspot_cls_{name}.pt'
                if not model_path.is_file(): continue
                model=H.load_classifier(name); baseline_models.append(rank01(predict(model,X0[mask]))); names.append(name)
                del model; torch.cuda.empty_cache()
        if not baseline_models: raise FileNotFoundError(f'No specialist models for fold {fold}')
        b=np.mean(baseline_models,axis=0); cr=rank01(ctx); k=max(1,int(round(len(fy)*RATE)))
        btp=tp_at(fy,b,k); base_tp+=btp; base_quota+=k
        row={'fold':fold,'n':len(fy),'positives':int(fy.sum()),'quota':k,'baseline_tp':btp,'context_tp':tp_at(fy,cr,k),'baseline_models':names,'protected_blends':{}}
        order=np.argsort(-b,kind='stable'); core=min(k,max(0,int(round(k*PROTECT_SHARE)))); pool=max(core,min(len(fy),int(round(len(fy)*POOL_SHARE))))
        available=order[core:pool]; extra=k-core
        if extra>len(available): raise RuntimeError('scaled pool cannot fill quota')
        for a in alphas:
            combo=(1-a)*b+a*cr; chosen=np.argsort(-combo[available],kind='stable')[:extra] if extra else np.zeros(0,dtype=int)
            selected=np.concatenate([order[:core],available[chosen]])
            tp=int(fy[selected].sum()); row['protected_blends'][str(a)]={'tp':tp,'quota':k,'f1':2*tp/(k+int(fy.sum()))}
            pooled[a]['tp']+=tp; pooled[a]['quota']+=k
        row['baseline_f1']=2*btp/(k+int(fy.sum())); rows.append(row)
        pooled_y.append(fy); pooled_base.append(b); pooled_ctx.append(cr)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    y_all=np.concatenate(pooled_y); b_all=np.concatenate(pooled_base); c_all=np.concatenate(pooled_ctx)
    global_k=max(1,int(round(len(y_all)*RATE))); global_base_tp=tp_at(y_all,b_all,global_k); global_ctx_tp=tp_at(y_all,c_all,global_k)
    global_core=min(global_k,max(0,int(round(global_k*PROTECT_SHARE))))
    global_pool=max(global_core,min(len(y_all),int(round(len(y_all)*POOL_SHARE))))
    global_order=np.argsort(-b_all,kind='stable'); global_available=global_order[global_core:global_pool]; global_extra=global_k-global_core
    if global_extra>len(global_available): raise RuntimeError('global scaled pool cannot fill quota')
    global_blends={}
    for a in alphas:
        combo=(1-a)*b_all+a*c_all
        chosen=np.argsort(-combo[global_available],kind='stable')[:global_extra] if global_extra else np.zeros(0,dtype=int)
        selected=np.concatenate([global_order[:global_core],global_available[chosen]])
        tp=int(y_all[selected].sum())
        global_blends[str(a)]={'tp':tp,'quota':global_k,'f1':2*tp/(global_k+int(y_all.sum()))}
    np.savez_compressed(RESULTS/'pv_palette_context_dg_quota_oof_ranks.npz',y=y_all.astype(np.uint8),claude_rank=b_all.astype(np.float32),context_rank=c_all.astype(np.float32))
    summary={'method':'30%-margin context model vs five-specialist Claude OOF ranks; simulate protected-core quota and pool per held-out group','validation':'group folds 0/1/2, pseudo-color views, quota scaled to 900/16377, fold 3 omitted because it has no positives','baseline_tp':base_tp,'quota':base_quota,'baseline_f1':2*base_tp/(base_quota+sum(int(z.sum()) for z in pooled_y)),'pooled_global_quota':{'n':len(y_all),'positives':int(y_all.sum()),'quota':global_k,'baseline_tp':global_base_tp,'baseline_f1':2*global_base_tp/(global_k+int(y_all.sum())),'context_tp':global_ctx_tp,'protected_blends':global_blends},'protected_blend_sweep':{str(a):{'tp':v['tp'],'quota':v['quota'],'f1':2*v['tp']/(v['quota']+sum(int(z.sum()) for z in pooled_y))} for a,v in pooled.items()},'folds':rows,'source_read_only':str(SOURCE)}
    out=RESULTS/'pv_palette_context_dg_quota_evaluation.json'; out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'summary':summary,'saved':str(out)},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__': main()

