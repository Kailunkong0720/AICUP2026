import os, sys, json, copy
from pathlib import Path
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

ROOT=Path(__import__("codex_paths").AICUP); WORK=ROOT/'work'; OUT=Path(__import__("codex_paths").CODEX)
sys.path.insert(0,str(WORK))
import hotspot_cls as H

MODEL=OUT/'models'/'pv_bce_cv'/'pv_bce_all_s23.pt'
RAW_IN=WORK/'preds_test_tta.json'
POLY_IN=WORK/'preds_test_v2b.json'
BASE=ROOT/'submission_TC_consq_eoFixA.json'
REASONS=json.load(open(WORK/'reasons_TC.json',encoding='utf-8'))
PRED_OUT=OUT/'results'/'preds_test_pv_bce.json'
SUB_OUT=OUT/'results'/'submission_pv_bce_candidate.json'

H.set_crop(64,96); H.set_margin(0)
raw=json.load(open(RAW_IN,encoding='utf-8'))
print('loaded raw detections',len(raw),flush=True)
model=H.build_model('timm:convnext_tiny.fb_in22k_ft_in1k')
model.load_state_dict(torch.load(MODEL,map_location='cpu',weights_only=True))
model=model.cuda().eval()
scored=0
for i,(key,objs) in enumerate(raw.items()):
    if '/IR/' not in key:
        continue
    targets=[o for o in objs if 'hot' in o and not o.get('color',False) and len(o.get('points',[]))>=3]
    if not targets:
        continue
    imgpath=ROOT/'9_30_test_set'/Path(*key.split('/'))
    gray=H.read_gray(str(imgpath))
    polys=[o['points'] for o in targets]
    med,std=H.image_stats(gray,polys)
    X=np.stack([H.make_input(gray,p,med,std) for p in polys])
    probs=H.predict(model,X)
    for o,p in zip(targets,probs): o['hot_bce']=float(p)
    scored+=len(targets)
    if (i+1)%100==0: print(f'inferred {i+1}/{len(raw)} images, scored={scored}',flush=True)
json.dump(raw,open(PRED_OUT,'w',encoding='utf-8'),ensure_ascii=False,separators=(',',':'))
print('saved scored test panels',scored,PRED_OUT,flush=True)

poly=json.load(open(POLY_IN,encoding='utf-8'))
sub=json.load(open(BASE,encoding='utf-8'))

def iou(a,b):
    try:
        A=Polygon(a); B=Polygon(b)
        if not A.is_valid: A=A.buffer(0)
        if not B.is_valid: B=B.buffer(0)
        u=A.union(B).area
        return A.intersection(B).area/u if u>0 else 0.0
    except Exception:
        return 0.0

def assign(A,B,threshold=0.65):
    if not A or not B: return {}
    M=np.zeros((len(A),len(B)),np.float32)
    for x,a in enumerate(A):
        for y,b in enumerate(B): M[x,y]=iou(a,b)
    rows,cols=linear_sum_assignment(-M)
    return {int(x):int(y) for x,y in zip(rows,cols) if M[x,y]>=threshold}

# Align the scoring detections to the polygon-v2 predictions, then to the shipped base submission.
score_by_base={}
for key in raw:
    if '/IR/' not in key or key not in poly or key not in sub: continue
    r_objs=[o for o in raw[key] if 'hot' in o and not o.get('color',False) and 'hot_bce' in o]
    p_objs=poly[key]
    # Map v2 polygon records back to the raw score records by their original geometry.
    rp=assign([o['points'] for o in r_objs],[o['points'] for o in p_objs],0.65)
    raw_for_poly={pidx:r_objs[ridx] for ridx,pidx in rp.items()}
    # Base submission has points_v2 polygons for IR; associate each object with its v2 detection.
    si=[j for j,o in enumerate(sub[key]) if o['label'] in ('solar_panel','hotspot')]
    sp=assign([sub[key][j]['points'] for j in si],[o['points_v2'] for o in p_objs],0.65)
    for sidx,pidx in sp.items():
        p=raw_for_poly.get(pidx)
        if p is not None:
            score_by_base[(key,si[sidx])]=float(p['hot_bce'])
print('matched base gray panels with BCE scores',len(score_by_base),flush=True)

# Keep EO geometry/text and all pseudo-color IR decisions from the best baseline; replace only gray-IR hotspot selection.
eo_crack={k.replace('/EO/','/IR/') for k,objs in sub.items() if '/EO/' in k and any(o['label']=='crack' for o in objs)}
old_gray=[]; candidates=[]
for key,objs in sub.items():
    if '/IR/' not in key: continue
    for j,o in enumerate(objs):
        score=score_by_base.get((key,j))
        if score is None: continue
        candidates.append((score,key,j))
        if o['label']=='hotspot': old_gray.append((key,j))
target=len(old_gray)
fixed={(k,j) for k,j in old_gray if k in eo_crack}
chosen=set(fixed)
per={}
for k,j in fixed: per[k]=per.get(k,0)+1
for score,key,j in sorted(candidates,key=lambda x:x[0],reverse=True):
    if len(chosen)>=target: break
    if (key,j) in chosen or per.get(key,0)>=1: continue
    chosen.add((key,j)); per[key]=per.get(key,0)+1
if len(chosen)<target:
    for k,j in old_gray:
        if len(chosen)>=target: break
        if (k,j) not in chosen: chosen.add((k,j))
print(f'gray hotspots target={target}, fixed EO-crack={len(fixed)}, selected={len(chosen)}, scored candidates={len(candidates)}',flush=True)
changes=0
for key,objs in sub.items():
    if '/IR/' not in key: continue
    eo_key=key.replace('/IR/','/EO/')
    has_crack=any(o['label']=='crack' for o in sub.get(eo_key,[]))
    reason=REASONS['hotspot_eo_crack' if has_crack else 'hotspot_eo_ok']
    for j,o in enumerate(objs):
        if (key,j) not in score_by_base: continue
        new='hotspot' if (key,j) in chosen else 'solar_panel'
        if o['label']!=new: changes+=1
        o['label']=new
        if new=='hotspot': o['reason']=reason
        else: o.pop('reason',None)
json.dump(sub,open(SUB_OUT,'w',encoding='utf-8'),ensure_ascii=False,allow_nan=False,separators=(',',':'))
summary={'candidate':str(SUB_OUT),'base_submission':str(BASE),'trained_model':str(MODEL),'scored_gray_ir_panels':scored,'matched_base_gray_panels':len(score_by_base),'baseline_gray_hotspots':target,'candidate_gray_hotspots':len(chosen),'fixed_gray_hotspots_on_eo_crack_images':len(fixed),'label_changes':changes,'color_ir_and_eo_predictions_preserved':True}
json.dump(summary,open(OUT/'results'/'pv_bce_submission_build.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False),flush=True)
