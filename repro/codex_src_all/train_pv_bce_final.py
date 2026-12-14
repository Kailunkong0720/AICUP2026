import os,sys,json,torch
from pathlib import Path
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
SOURCE_WORK=Path(__import__("os").path.join(__import__("codex_paths").AICUP, "work")); OUT=Path(__import__("codex_paths").CODEX)
sys.path.insert(0,str(SOURCE_WORK))
import hotspot_cls as H
X,y,ids=H.load_dataset()
model=H.fit(X,y,torch.ones(len(y),dtype=torch.bool).numpy(),va=None,EPOCHS=12,arch='timm:convnext_tiny.fb_in22k_ft_in1k',seed=23,lr=1e-4,wd=0.01)
out=OUT/'models'/'pv_bce_cv'/'pv_bce_all_s23.pt'; torch.save(model.state_dict(),out)
json.dump({'arch':'timm:convnext_tiny.fb_in22k_ft_in1k','epochs':12,'lr':1e-4,'seed':23,'train_samples':len(y),'hotspot_positive':int(y.sum()),'weights':str(out)},open(OUT/'results'/'pv_bce_final_training.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
print('saved',out,flush=True)
