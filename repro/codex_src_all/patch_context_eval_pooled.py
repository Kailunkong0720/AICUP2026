from pathlib import Path
p=Path(__import__("os").path.join(__import__("codex_paths").CODEX, "src", "eval_pv_context_dg_quota.py"))
s=p.read_text(encoding='utf-8')
needle="    summary={'method':"
insert='''    y_all=np.concatenate(pooled_y); b_all=np.concatenate(pooled_base); c_all=np.concatenate(pooled_ctx)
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
    '''
if s.count(needle)!=1: raise RuntimeError(f'expected one summary insertion point, got {s.count(needle)}')
s=s.replace(needle,insert+needle,1)
old="'baseline_f1':2*base_tp/(base_quota+sum(int(z.sum()) for z in pooled_y)),'protected_blend_sweep':"
new="'baseline_f1':2*base_tp/(base_quota+sum(int(z.sum()) for z in pooled_y)),'pooled_global_quota':{'n':len(y_all),'positives':int(y_all.sum()),'quota':global_k,'baseline_tp':global_base_tp,'baseline_f1':2*global_base_tp/(global_k+int(y_all.sum())),'context_tp':global_ctx_tp,'protected_blends':global_blends},'protected_blend_sweep':"
if s.count(old)!=1: raise RuntimeError(f'expected one summary key insertion point, got {s.count(old)}')
s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8')
print('patched global pooled-quota simulation')
