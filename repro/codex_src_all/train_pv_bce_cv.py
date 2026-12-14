import os, sys, json, random
from pathlib import Path
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
SOURCE_WORK=Path(__import__("os").path.join(__import__("codex_paths").AICUP, "work"))
OUT=Path(__import__("codex_paths").CODEX)
sys.path.insert(0,str(SOURCE_WORK))
import numpy as np, torch
import hotspot_cls as H
from mix_scores import pct_rank
sys.path.insert(0,str(OUT/'src'))
from train_pv_supcon import metrics, baseline_scores
MODEL_DIR=OUT/'models'/'pv_bce_cv'; RESULT_DIR=OUT/'results'
MODEL_DIR.mkdir(parents=True,exist_ok=True); RESULT_DIR.mkdir(parents=True,exist_ok=True)
X,y,ids=H.load_dataset(); foldmap=json.load(open(SOURCE_WORK/'folds.json',encoding='utf-8'))
rows=[]
for fold in ('0','1','2'):
    val=np.isin(ids,foldmap[fold]); tr=~val
    print(f'fold={fold} train={tr.sum()} (+{int(y[tr].sum())}) val={val.sum()} (+{int(y[val].sum())})',flush=True)
    model=H.fit(X,y,tr,va=val,EPOCHS=12,arch='timm:convnext_tiny.fb_in22k_ft_in1k',seed=23,lr=1e-4,wd=0.01)
    torch.save(model.state_dict(),MODEL_DIR/f'pv_bce_f{fold}_s23.pt')
    pred=H.predict(model,X[val]); met=metrics(y[val],pred,ids[val]); base,used=baseline_scores(fold,X[val])
    item={'fold':fold,'bce':met,'baseline_models':used,'baseline':metrics(y[val],base,ids[val])}
    item['blend_10pct']=metrics(y[val],0.9*base+0.1*pct_rank(pred),ids[val])
    rows.append(item); json.dump(item,open(RESULT_DIR/f'pv_bce_f{fold}_s23.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
    print(json.dumps(item,ensure_ascii=False),flush=True)
    del model; torch.cuda.empty_cache()
summary={'config':{'method':'BCE only, existing hotspot_cls.fit; backbone matching Claude ConvNeXt-Tiny in22k_ft_in1k','epochs':12,'lr':1e-4,'seed':23,'split':'existing group folds'},'folds':rows}
json.dump(summary,open(RESULT_DIR/'pv_bce_cv_summary.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
for key in ('bce','baseline','blend_10pct'):
    vals={m:round(float(np.mean([r[key][m] for r in rows])),5) for m in ('auc','ap','f1_top_250','f1_cap1','f1_cap2')}
    print(key,json.dumps(vals,ensure_ascii=False),flush=True)
