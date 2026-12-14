import json
from pathlib import Path
import numpy as np
R=Path(__import__("os").path.join(__import__("codex_paths").CODEX, "results")); A=np.load(R/'pv_palette_context_dg_quota_oof_ranks.npz',allow_pickle=False)
y=A['y'].astype(np.uint8); base=A['claude_rank'].astype(np.float64); ctx=A['context_rank'].astype(np.float64)
fold_ids=np.concatenate([np.full(len(np.load(R/f'pv_palette_context_dg_f{f}_s23_oof_scores.npz',allow_pickle=False)['ids']),f) for f in ('0','1','2')])
if len(fold_ids)!=len(y): raise RuntimeError('fold OOF rank alignment mismatch')
rate=900/16377; quota=int(round(len(y)*rate)); core=min(quota,int(round(quota*790/900))); pool=min(len(y),max(core,int(round(len(y)*1400/16377)))); order=np.argsort(-base,kind='stable'); avail=order[core:pool]; extra=quota-core

def row(tp): return {'tp':int(tp),'quota':quota,'f1':float(2*tp/(quota+int(y.sum()))),'fold_tp':{str(f):int(y[tp_idx & (fold_ids==f)].sum()) for f in ()}}
base_sel=order[:quota]; base_tp=int(y[base_sel].sum()); ctx_sel=np.argsort(-ctx,kind='stable')[:quota]; ctx_tp=int(y[ctx_sel].sum())
results=[]
for ai in range(0,41):
    a=ai/40
    comb=(1-a)*base+a*ctx
    chosen=np.argsort(-comb[avail],kind='stable')[:extra]
    sel=np.concatenate([order[:core],avail[chosen]])
    fstats={str(f):{'selected':int(np.sum(fold_ids[sel]==f)),'tp':int(y[sel][fold_ids[sel]==f].sum())} for f in ('0','1','2')}
    tp=int(y[sel].sum())
    results.append({'alpha':a,'tp':tp,'f1':float(2*tp/(quota+int(y.sum()))),'folds':fstats})
best=max(r['tp'] for r in results)
summary={'n':len(y),'positives':int(y.sum()),'quota':quota,'core_protected':core,'pool':pool,'baseline_tp':base_tp,'context_only_tp':ctx_tp,'best_tp':best,'best_alphas':[r['alpha'] for r in results if r['tp']==best],'sweep':results}
(R/'pv_palette_context_dg_weight_sweep.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
for r in results:
    if r['alpha'] in (0,0.1,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.7,0.8,1): print(json.dumps(r,ensure_ascii=False))
print(json.dumps({'summary':{k:v for k,v in summary.items() if k!='sweep'},'saved':str(R/'pv_palette_context_dg_weight_sweep.json')},ensure_ascii=False,indent=2))
