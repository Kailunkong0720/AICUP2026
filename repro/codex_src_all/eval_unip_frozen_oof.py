"""Frozen UNIP-S feature probe on AIDEA's held-out image groups."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT=Path(__import__("codex_paths").CODEX); SOURCE=Path(__import__("codex_paths").AICUP); WORK=SOURCE/'work'
CACHE=ROOT/'cache'/'pv_color_panel_views_v1.npz'; CKPT=ROOT/'cache'/'hf'/'unip_vit_small_by_mae_large.pth'
RESULTS=ROOT/'results'; FOLD_IDS=('0','1','2'); RATE=900/16377; POOL_SHARE=1400/16377; PROTECT_SHARE=790/900
MEAN=0.3801; STD=0.1871

def rank01(x):
 x=np.asarray(x,dtype=np.float64)
 return np.argsort(np.argsort(x,kind='stable'),kind='stable')/max(len(x)-1,1)

def load_unip():
 sys.path.insert(0,str(ROOT/'experiments'/'UNIP'/'UNIP_pretraining'))
 import models_unip
 with torch.serialization.safe_globals([argparse.Namespace]): d=torch.load(CKPT,map_location='cpu',weights_only=True)
 m=models_unip.unip_vit_small_patch16()
 ret=m.load_state_dict(d['model'],strict=True)
 if ret.missing_keys or ret.unexpected_keys: raise RuntimeError('UNIP checkpoint did not load strictly')
 return m.cuda().eval(),int(d.get('epoch',-1))

def embed(model,X,batch=64):
 out=[]
 with torch.inference_mode():
  for start in range(0,len(X),batch):
   a=torch.from_numpy(np.asarray(X[start:start+batch,2:3],dtype=np.float32)).cuda()
   # preserve the vertical panel aspect ratio, then center-pad to the 224 square
   a=F.interpolate(a,size=(224,150),mode='bicubic',align_corners=False)
   a=F.pad(a,(37,37,0,0),value=MEAN).expand(-1,3,-1,-1)
   a=(a-MEAN)/STD
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
    z=model.patch_embed(a); z=z+model.pos_embed[:,1:,:]
    cls=(model.cls_token+model.pos_embed[:,:1,:]).expand(z.shape[0],-1,-1)
    z=torch.cat([cls,z],dim=1)
    for blk in model.blocks: z=blk(z)
    z=model.norm(z.float())
   feat=torch.cat([z[:,0],z[:,1:].mean(1)],dim=1)
   out.append(feat.cpu().numpy().astype(np.float32))
   if (start//batch)%50==0: print(f'embedded {min(start+batch,len(X))}/{len(X)}',flush=True)
 return np.concatenate(out)

def tp_at(y,s,k): return int(np.asarray(y,dtype=np.uint8)[np.argsort(-s,kind='stable')[:k]].sum())

def main():
 if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
 d=np.load(CACHE,allow_pickle=False); X,y,ids=d['X_color'],d['y'].astype(np.uint8),d['ids'].astype(str)
 foldmap=json.loads((WORK/'folds.json').read_text(encoding='utf-8'))
 folds=[]
 for f in FOLD_IDS:
  mask=np.isin(ids,foldmap[f]); folds.append((f,mask))
 used=np.logical_or.reduce([m for _,m in folds]); Xu=X[used]
 model,epoch=load_unip(); print(f'loaded UNIP-S MAE-L checkpoint epoch={epoch}, panels={len(Xu)}',flush=True)
 feats=embed(model,Xu); del model; torch.cuda.empty_cache()
 results=[]; all_y=[]; all_unip=[]; all_ids=[]
 basefile=np.load(RESULTS/'pv_palette_context_dg_quota_oof_ranks.npz',allow_pickle=False)
 yy_used=y[used]; ids_used=ids[used]
 for f,mask in folds:
  val=mask[used]; fit=~val
  clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,class_weight='balanced',max_iter=300,solver='lbfgs'))
  clf.fit(feats[fit],yy_used[fit]); score=clf.predict_proba(feats[val])[:,1]
  rank=rank01(score)
  results.append({'fold':f,'n':int(val.sum()),'positives':int(yy_used[val].sum()),'ap':float(average_precision_score(yy_used[val],score)),'auc':float(roc_auc_score(yy_used[val],score)) if len(np.unique(yy_used[val]))>1 else None,'tp_at_fold_quota':tp_at(yy_used[val],score,max(1,round(int(val.sum())*RATE)))})
  all_y.append(yy_used[val]); all_unip.append(rank); all_ids.append(ids_used[val])
  print(json.dumps(results[-1]),flush=True)
 # The comparison cache contains the specialist ranks in the same fold order.
 y_all=np.concatenate(all_y); c_all=np.concatenate(all_unip); ids_all=np.concatenate(all_ids)
 if not np.array_equal(basefile['y'],y_all): raise RuntimeError('OOF labels/order mismatch with context quota baseline')
 b_all=basefile['claude_rank'].astype(np.float64)
 k=max(1,round(len(y_all)*RATE)); baseline=tp_at(y_all,b_all,k); unip_tp=tp_at(y_all,c_all,k)
 core=min(k,round(k*PROTECT_SHARE)); pool=max(core,min(len(y_all),round(len(y_all)*POOL_SHARE))); order=np.argsort(-b_all,kind='stable'); avail=order[core:pool]; extra=k-core
 blends={}
 for alpha in (0.1,0.25,0.5,0.75,1.0):
  combo=(1-alpha)*b_all+alpha*c_all
  selected=np.r_[order[:core],avail[np.argsort(-combo[avail],kind='stable')[:extra]]]
  blends[str(alpha)]={'tp':int(y_all[selected].sum()),'quota':k,'f1':float(2*y_all[selected].sum()/(k+y_all.sum()))}
 out={'checkpoint':'casiatao/UNIP unip_vit_small_by_mae_large.pth','features':'UNIP normalized CLS + mean patch; 64x96 crop aspect-preserved to 224 and center-padded','head':'group-held-out StandardScaler + logistic regression C=1, class_weight=balanced','folds':results,'pooled_global_quota':{'n':len(y_all),'positives':int(y_all.sum()),'quota':k,'baseline_tp':baseline,'unip_tp':unip_tp,'protected_blends_790_pool1400':blends},'limitations':'single frozen encoder and one fixed linear-head setting; not leaderboard-scored'}
 (RESULTS/'unip_frozen_oof_v1.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
 np.savez_compressed(RESULTS/'unip_frozen_oof_scores_v1.npz',y=y_all,ids=ids_all,unip_rank=c_all,baseline_rank=b_all.astype(np.float32))
 print(json.dumps({'saved':str(RESULTS/'unip_frozen_oof_v1.json'),'pooled_global_quota':out['pooled_global_quota']},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__': main()
