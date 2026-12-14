# -*- coding: utf-8 -*-
"""Build a leaderboard probe submission from cross-fitted PV-HSD-to-AICUP MIL heads.

Keeps every polygon and all non-IR outputs unchanged. Re-ranks the existing IR
panel objects with the learned MIL ensemble; K is held fixed to the A80 baseline
for a controlled ranking-only comparison.
"""
import copy,json,pathlib,sys
import cv2,numpy as np,torch,torch.nn as nn
from ultralytics import YOLO
ROOT=pathlib.Path(__file__).resolve().parents[2];WORK=ROOT/"work";MODEL_DIR=WORK/"pvhsd_hotspot_model"/"mil_transfer"
BASE=ROOT/"FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json"
WEIGHTS=pathlib.Path((lambda q: (__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), __import__("ext_path").dev(q))[1])(r"D:\AICUP_ext\PV-HSD-2025\runs\pvhsd_local_hotspot_yolo11m_1024_group20_aug1\weights\best.pt"))
OUT=ROOT/"codex_aicup_upload"/"submission_PVHSD_MIL_rank1108_seed27112026.json"
sys.path.insert(0,str(WORK));import hotspot_cls as H
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
class SmoothMIL(nn.Module):
 def __init__(self):
  super().__init__();self.head=nn.Sequential(nn.Conv2d(512,64,1),nn.GELU(),nn.Dropout2d(.15),nn.Conv2d(64,1,1))
 def forward(self,x):
  z=self.head(x).flatten(1);return .35*(torch.logsumexp(z/.35,dim=1)-np.log(z.shape[1]))
def read_gray(path):
 im=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
 if im is None:raise RuntimeError(f"decode failed: {path}")
 return cv2.cvtColor(H.normalize_ir(im),cv2.COLOR_BGR2GRAY)
@torch.no_grad()
def main():
 if DEVICE.type!="cuda":raise RuntimeError("CUDA unavailable")
 data=json.loads(BASE.read_text(encoding="utf-8")); heads=[]
 for f in (0,1,2):
  h=SmoothMIL().to(DEVICE);h.load_state_dict(torch.load(MODEL_DIR/f"fold{f}_head.pt",map_location="cpu",weights_only=True));h.eval();heads.append(h)
 yolo=YOLO(str(WEIGHTS));det=yolo.model.to(DEVICE).eval()
 for p in det.parameters():p.requires_grad_(False)
 captured=[];hook=det.model[4].register_forward_hook(lambda _m,_i,o:captured.append(o))
 entries=[];scores=[];batch=[];batch_meta=[]
 def flush():
  if not batch:return
  x=torch.from_numpy(np.stack(batch)).to(DEVICE,dtype=torch.float32).repeat(1,3,1,1)
  captured.clear();det(x);feat=captured[-1].float()
  ps=[torch.sigmoid(h(feat)).cpu().numpy() for h in heads]
  scores.extend(np.mean(ps,axis=0).tolist());batch.clear();batch_meta.clear()
 for key,objs in data.items():
  if "/IR/" not in key:continue
  name=key.rsplit("/",1)[-1];img=ROOT/"9_30_test_set"/"test"/"IR"/"image"/name;gray=read_gray(img)
  polys=[o["points"] for o in objs if o.get("label") in ("solar_panel","hotspot")]
  if not polys:continue
  med,std=H.image_stats(gray,polys)
  for oi,o in enumerate(objs):
   if o.get("label") not in ("solar_panel","hotspot"):continue
   batch.append(H.make_input(gray,o["points"],med,std)[2:3])
   entries.append((key,oi))
   if len(batch)>=24:flush()
  if len(entries)%5000<100:print(f"scored {len(entries)} panels",flush=True)
 flush();hook.remove()
 if len(entries)!=len(scores):raise RuntimeError("score alignment mismatch")
 old_k=sum(o.get("label")=="hotspot" for k,v in data.items() if "/IR/" in k for o in v)
 order=np.argsort(-np.asarray(scores),kind="stable");chosen=set(order[:old_k])
 out=copy.deepcopy(data);reason_counts={}
 for k,v in data.items():
  if "/IR/" not in k:continue
  for o in v:
   if o.get("label")=="hotspot":reason_counts[o.get("reason","")]=reason_counts.get(o.get("reason",""),0)+1
 default_reason=max(reason_counts,key=reason_counts.get) if reason_counts else ""
 for i,(k,oi) in enumerate(entries):
  old=data[k][oi];o=out[k][oi]
  if i in chosen:
   o["label"]="hotspot"
   # Retain the original root-cause reason for panels already labeled hotspot.
   # Newly promoted panels have no learned cause prediction; this generic fallback
   # is explicitly not considered validated for F1_TEXT.
   if old.get("label")!="hotspot":o["reason"]=default_reason
  else:o["label"]="solar_panel";o.pop("reason",None)
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(out,ensure_ascii=False),encoding="utf-8")
 check=json.loads(OUT.read_text(encoding="utf-8"));new_k=sum(o.get("label")=="hotspot" for k,v in check.items() if "/IR/" in k for o in v)
 if new_k!=old_k:raise RuntimeError(f"hotspot count changed unexpectedly: {old_k}->{new_k}")
 if sum(len(v) for v in check.values())!=sum(len(v) for v in data.values()):raise RuntimeError("object count changed")
 print(json.dumps({"output":str(OUT),"ir_panels":len(entries),"hotspots":new_k,"changed_labels":sum(data[k][oi].get("label") != out[k][oi].get("label") for k,oi in entries),"sha256":__import__('hashlib').sha256(OUT.read_bytes()).hexdigest()},indent=2),flush=True)
if __name__=="__main__":main()


