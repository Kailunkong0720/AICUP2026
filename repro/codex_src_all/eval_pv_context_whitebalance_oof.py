"""OOF white-balance test-time augmentation probe for palette-IR crops."""
import json,sys,cv2
from pathlib import Path
import numpy as np, torch
ROOT=Path(__import__("codex_paths").CODEX); SOURCE=Path(__import__("codex_paths").AICUP); WORK=SOURCE/'work'
sys.path.insert(0,str(WORK)); import hotspot_cls as H
RESULTS=ROOT/'results'; CACHE=ROOT/'cache'/'pv_color_panel_views_v1.npz'; MODELS=ROOT/'models'/'pv_palette_context_dg'
ARCH='timm:convnext_tiny.fb_in22k_ft_in1k'; RATE=900/16377; PROTECT_SHARE=790/900; POOL_SHARE=1400/16377

def rank01(x):
 x=np.asarray(x,dtype=np.float64); return np.argsort(np.argsort(x,kind='stable'),kind='stable')/max(len(x)-1,1)
def ap_rank(y,s):
 order=np.argsort(-s,kind='stable'); z=np.asarray(y,dtype=np.uint8)[order]; pos=int(z.sum())
 return float(((np.cumsum(z)/np.arange(1,len(z)+1))*z).sum()/max(pos,1))
def pred(m,X,batch=256):
 out=[];m.eval()
 with torch.inference_mode():
  for s in range(0,len(X),batch):
   xb=torch.from_numpy(np.asarray(X[s:s+batch],dtype=np.float32)).cuda()
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16): z=m(xb).squeeze(1)
   out.append(torch.sigmoid(z.float()).cpu().numpy())
 return np.concatenate(out)
def adjust(img,method):
 x=img.astype(np.float32); mask=np.max(x,axis=2)>20
 if not np.any(mask): return img
 if method=='grayworld':
  means=x[mask].mean(axis=0); target=float(np.exp(np.log(np.maximum(means,1)).mean())); gains=np.clip(target/np.maximum(means,1),0.85,1.15)
 elif method=='whitepatch':
  hi=np.percentile(x[mask],99.0,axis=0); target=float(np.mean(hi)); gains=np.clip(target/np.maximum(hi,1),0.85,1.15)
 else: raise ValueError(method)
 return np.clip(x*gains.reshape(1,1,3),0,255).astype(np.uint8)
def make_x(img,polys):
 norm=H.normalize_ir(img); gray=cv2.cvtColor(norm,cv2.COLOR_BGR2GRAY); med,std=H.image_stats(gray,polys)
 return np.stack([H.make_input(gray,p,med,std) for p in polys]).astype(np.float32)
def main():
 if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
 H.set_crop(64,96);H.set_margin(.3)
 cache=np.load(CACHE,allow_pickle=False);X0,y0,ids0=cache['X_color'],cache['y'].astype(np.uint8),cache['ids'].astype(str)
 foldmap=json.loads((WORK/'folds.json').read_text(encoding='utf-8'))
 q=np.load(RESULTS/'pv_palette_context_dg_quota_oof_ranks.npz',allow_pickle=False); y_all=q['y'].astype(np.uint8); base=q['claude_rank'].astype(np.float64)
 rows_by_method={m:[] for m in ('grayworld','whitepatch')}; orig=[]; ids_all=[]
 labels=sorted((SOURCE/'9_16_train_set'/'train'/'IR'/'label').glob('*.json'))
 offset=0
 for fold in ('0','1','2'):
  val_ids=set(foldmap[fold]); needed_ids=[]; yvals=[]; views={m:[] for m in rows_by_method}
  for jf in labels:
   ident=jf.stem
   if ident not in val_ids: continue
   d=json.loads(jf.read_text(encoding='utf-8')); shapes=[s for s in d['shapes'] if len(s.get('points',[]))>=3]; polys=[s['points'] for s in shapes]
   p=WORK/'color_val'/'IR'/f'{ident}.jpg'; img=cv2.imdecode(np.fromfile(str(p),dtype=np.uint8),cv2.IMREAD_COLOR)
   if img is None: raise RuntimeError(f'bad image {p}')
   needed_ids.extend([ident]*len(shapes)); yvals.extend([int(s['label']=='hotspot') for s in shapes])
   for method in views: views[method].append(make_x(adjust(img,method),polys))
  ids=np.asarray(needed_ids,dtype=str); yy=np.asarray(yvals,dtype=np.uint8); mask=np.isin(ids0,list(val_ids))
  if not np.array_equal(ids,ids0[mask]) or not np.array_equal(yy,y0[mask]):
   print('alignment',fold,len(ids),int(mask.sum()),'ids_mismatch',int(np.sum(ids!=ids0[mask])),'y_mismatch',int(np.sum(yy!=y0[mask])),flush=True)
   raise RuntimeError(f'OOF row mismatch fold {fold}')
  f=np.load(RESULTS/f'pv_palette_context_dg_f{fold}_s23_oof_scores.npz',allow_pickle=False); original=f['context_score'].astype(np.float64)
  if not np.array_equal(f['ids'].astype(str),ids): raise RuntimeError('context score ID mismatch')
  model=H.build_model(ARCH).cuda().eval(); state=torch.load(MODELS/f'pv_palette_context_dg_f{fold}_s23_bestap.pt',map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True)
  orig_rank=rank01(original); orig.append(orig_rank); ids_all.append(ids)
  for method in views:
   xb=np.concatenate(views[method]); sc=pred(model,xb); rows_by_method[method].append((yy,orig_rank,rank01(sc)))
  print(f'fold={fold} images={len(val_ids)} panels={len(ids)} done',flush=True)
  del model;torch.cuda.empty_cache()
 # The official-like policy ranks per OOF fold, then applies one global quota to the pooled validation groups.
 if not np.array_equal(np.concatenate([r[0] for r in rows_by_method['grayworld']]),y_all): raise RuntimeError('pooled OOF label/order mismatch')
 def evaluate(method,alpha):
  c=np.concatenate([((1-alpha)*o+alpha*wb) for _,o,wb in rows_by_method[method]])
  combo=.5*base+.5*c; k=max(1,round(len(y_all)*RATE));core=min(k,round(k*PROTECT_SHARE));pool=max(core,min(len(y_all),round(len(y_all)*POOL_SHARE)))
  order=np.argsort(-base,kind='stable'); avail=order[core:pool]; extra=k-core
  selected=np.r_[order[:core],avail[np.argsort(-combo[avail],kind='stable')[:extra]]]
  return {'tp':int(y_all[selected].sum()),'quota':k,'f1':float(2*y_all[selected].sum()/(k+y_all.sum()))}
 summary={'method':'mild channel-gain white balance TTA on pseudo-color training views; gains clipped to [0.85,1.15]','baseline_context_50pct_blend':{'tp':None},'folds':{},'global_quota_blends':{}}
 base_combo=.5*base+.5*np.concatenate(orig); k=max(1,round(len(y_all)*RATE));core=min(k,round(k*PROTECT_SHARE));pool=max(core,min(len(y_all),round(len(y_all)*POOL_SHARE)));order=np.argsort(-base,kind='stable');avail=order[core:pool];extra=k-core;sel=np.r_[order[:core],avail[np.argsort(-base_combo[avail],kind='stable')[:extra]]]
 summary['baseline_context_50pct_blend']={'tp':int(y_all[sel].sum()),'quota':k,'f1':float(2*y_all[sel].sum()/(k+y_all.sum()))}
 for m in rows_by_method:
  summary['folds'][m]=[]
  for fold,(yy,o,wb) in zip(('0','1','2'),rows_by_method[m]):
   qfold=max(1,round(len(yy)*RATE)); summary['folds'][m].append({'fold':fold,'orig_ap':ap_rank(yy,o),'wb_ap':ap_rank(yy,wb),'orig_tp_at_fold_quota':int(yy[np.argsort(-o,kind='stable')[:qfold]].sum()),'wb_tp_at_fold_quota':int(yy[np.argsort(-wb,kind='stable')[:qfold]].sum())})
  for a in (0.25,0.5,0.75,1.0): summary['global_quota_blends'][m+f'_wb{a}']=evaluate(m,a)
 out=RESULTS/'pv_palette_context_whitebalance_oof.json';out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 np.savez_compressed(RESULTS/'pv_palette_context_whitebalance_oof_scores.npz',y=y_all,claude_rank=base,context_rank=np.concatenate(orig),grayworld_rank=np.concatenate([r[2] for r in rows_by_method['grayworld']]),whitepatch_rank=np.concatenate([r[2] for r in rows_by_method['whitepatch']]))
 print(json.dumps({'saved':str(out),'baseline':summary['baseline_context_50pct_blend'],'global_quota_blends':summary['global_quota_blends']},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()

