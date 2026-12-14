# -*- coding: utf-8 -*-
"""External PV-HSD detector transfer probe on AICUP whole-panel labels.

Scores each annotated panel by the strongest PV-HSD local-hotspot detection
whose center falls inside that panel. Uses no AICUP labels for fitting or tuning.
"""
from __future__ import annotations
import csv, json, pathlib, sys
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "9_16_train_set" / "train" / "IR"
WEIGHTS = pathlib.Path((lambda q: (__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), __import__("ext_path").dev(q))[1])(r"D:\AICUP_ext\PV-HSD-2025\runs\pvhsd_local_hotspot_yolo11m_p2_1024_group20_aug1_retry\weights\best.pt"))
OUT = ROOT / "work" / "pvhsd_hotspot_model" / "aicup_transfer_p2"

def read_bgr(p: pathlib.Path):
    raw = np.fromfile(str(p), dtype=np.uint8)
    im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"cannot decode {p}")
    return im

def in_poly(x, y, poly):
    return cv2.pointPolygonTest(np.asarray(poly, np.float32), (float(x), float(y)), False) >= 0

def auc(y, s):
    y=np.asarray(y, bool); s=np.asarray(s, np.float64)
    n1=int(y.sum()); n0=len(y)-n1
    if not n1 or not n0: return float("nan")
    order=np.argsort(s, kind="mergesort"); ranks=np.empty(len(s), np.float64)
    ranks[order]=np.arange(1,len(s)+1)
    # average ranks for ties
    vals, inv, cnt=np.unique(s, return_inverse=True, return_counts=True)
    sums=np.bincount(inv, weights=ranks); means=sums/cnt
    ranks=means[inv]
    return float((ranks[y].sum()-n1*(n1+1)/2)/(n1*n0))

def ap(y, s):
    y=np.asarray(y, bool); s=np.asarray(s, np.float64)
    n=int(y.sum())
    if n==0: return float("nan")
    order=np.argsort(-s, kind="mergesort"); yy=y[order]
    tp=np.cumsum(yy); precision=tp/(np.arange(len(yy))+1)
    return float((precision*yy).sum()/n)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folds=json.loads((ROOT/"work"/"folds.json").read_text(encoding="utf-8"))
    rows=[]
    model=YOLO(str(WEIGHTS))
    labels=sorted((DATA/"label").glob("*.json"))
    for k, jf in enumerate(labels,1):
        stem=jf.stem; ip=DATA/"image"/(stem+".jpg")
        ann=json.loads(jf.read_text(encoding="utf-8"))
        shapes=[z for z in ann.get("shapes",[]) if len(z.get("points",[]))>=3]
        im=read_bgr(ip)
        pred=model.predict(source=im, imgsz=1024, conf=0.001, iou=0.7, max_det=500, device=0, verbose=False)[0]
        if pred.boxes is None or len(pred.boxes)==0:
            boxes=np.zeros((0,5),np.float32)
        else:
            xy=pred.boxes.xyxy.cpu().numpy(); cf=pred.boxes.conf.cpu().numpy()
            boxes=np.column_stack([xy,cf]).astype(np.float32)
        for sh in shapes:
            pts=sh["points"]; vals=[]; areas=[]
            for b in boxes:
                cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2
                if in_poly(cx,cy,pts):
                    vals.append(float(b[4])); areas.append(float(max(0,b[2]-b[0])*max(0,b[3]-b[1])))
            vals.sort(reverse=True)
            rows.append({"image_id":stem,"label":int(sh.get("label")=="hotspot"),
                         "max_conf":vals[0] if vals else 0.0,
                         "top3_mean":float(np.mean(vals[:3])) if vals else 0.0,
                         "count_conf01":sum(v>=.1 for v in vals),"fold":-1})
        if k%25==0: print(f"inferred {k}/{len(labels)} images",flush=True)
    fold_sets={str(i):set(v) for i,v in folds.items()}
    for row in rows:
        row["fold"]=next((int(f) for f,ids in fold_sets.items() if row["image_id"] in ids),-1)
    metrics={"weights":str(WEIGHTS),"images":len(labels),"panels":len(rows),"folds":{}}
    for name,idx in [("all",np.ones(len(rows),bool))]+[(f"fold_{f}",np.array([r["fold"]==int(f) for r in rows])) for f in folds]:
        yy=np.array([r["label"] for r in rows])[idx]
        metrics["folds"][name]={"n":int(idx.sum()),"positive":int(yy.sum()),
            "max_conf_auc":auc(yy,np.array([r["max_conf"] for r in rows])[idx]),
            "max_conf_ap":ap(yy,np.array([r["max_conf"] for r in rows])[idx]),
            "top3_mean_auc":auc(yy,np.array([r["top3_mean"] for r in rows])[idx])}
    with (OUT/"scores.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=="__main__": main()


