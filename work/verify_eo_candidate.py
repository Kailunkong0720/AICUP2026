# Validate an algorithmic EO repair candidate without per-image exceptions.
import hashlib, json, math, sys
from pathlib import Path
from shapely.geometry import Polygon
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'FINAL_submission_AUTO_OBBT_EOP.json'
CAND = ROOT / 'codex_aicup_upload' / 'submission_AUTO_OBBT_EOP_EOrepair.json'
a=json.loads(BASE.read_text(encoding='utf-8')); b=json.loads(CAND.read_text(encoding='utf-8'))
assert a.keys()==b.keys()
changed=[k for k in a if a[k]!=b[k]]
assert all('/EO/' in k for k in changed), 'non-EO modality changed'
count={}
invalid=[]
for k, arr in b.items():
    for i,o in enumerate(arr):
        lab=o.get('label'); count[lab]=count.get(lab,0)+1
        pts=o.get('points',[])
        if lab not in {'solar_panel','hotspot','crack'} or len(pts)<3 or any(len(p)!=2 or not all(math.isfinite(float(v)) for v in p) for p in pts):
            invalid.append((k,i,'schema')); continue
        q=Polygon(pts)
        if not q.is_valid or q.area<=0: invalid.append((k,i,'geometry'))
ca={x:sum(o.get('label')==x for arr in a.values() for o in arr) for x in ('solar_panel','hotspot','crack')}
cb={x:sum(o.get('label')==x for arr in b.values() for o in arr) for x in ('solar_panel','hotspot','crack')}
assert ca['hotspot']==cb['hotspot'] and ca['crack']==cb['crack']
assert not invalid, invalid[:5]
print({'images':len(b),'changed_EO_images':len(changed),'changed_polygons':sum(len(a[k])+len(b[k]) for k in changed),'labels':cb,'invalid':len(invalid),'sha256':hashlib.sha256(CAND.read_bytes()).hexdigest().upper(),'bytes':CAND.stat().st_size})
