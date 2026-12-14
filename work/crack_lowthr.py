# -*- coding: utf-8 -*-
"""EO crack 低門檻重跑（10/28）：找被門檻 0.5 擋掉、或模型只給低分的 crack 候選。
crack 只有 54 個：每補對 1 個約 crack F1 +0.009（總分約 +0.002）→ 值得逐一目視。
模型 = 產生 crack 的 EO 模型 runs/EO（YOLO11m-seg 1280），conf 0.05，只取 crack 類；和提交檔現有 crack 重疊（IoU ≥ 0.3）的不列。
輸出 crack_lowthr.json 與 tools/crack_lowthr_*.jpg（每張 8 個候選：左 = 面板放大、右 = 全圖位置）。
用法：python crack_lowthr.py [run=EO] [conf=0.05]
"""
import json, os, sys, glob
import numpy as np
import cv2
from ultralytics import YOLO
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def iou(a, b):
    pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
    u = pa.union(pb).area
    return pa.intersection(pb).area / u if u > 0 else 0.0


def main(run, conf):
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_strip_or_dense_trk.json"), encoding="utf-8"))
    model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))
    names = model.names
    crack_id = [i for i, n in names.items() if n == "crack"][0]
    files = sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", "EO", "image", "*.jpg")))
    cands = []
    for f in files:
        k = "test/EO/image/" + os.path.basename(f)
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        r = model.predict(img, imgsz=1280, conf=conf, classes=[crack_id], verbose=False, retina_masks=True)[0]
        if r.masks is None:
            continue
        have = [o["points"] for o in S[k] if o["label"] == "crack"]
        for poly, c in zip(r.masks.xy, r.boxes.conf.cpu().numpy()):
            if len(poly) < 3:
                continue
            hull = cv2.convexHull(poly.astype(np.float32)).reshape(-1, 2).tolist()
            if any(iou(hull, h) >= 0.3 for h in have):
                continue
            cands.append({"k": k, "conf": round(float(c), 3), "points": [[round(x, 1), round(y, 1)] for x, y in hull],
                          "img_has_crack": bool(have)})
    cands.sort(key=lambda c: -c["conf"])
    json.dump(cands, open(os.path.join(HERE, "crack_lowthr.json"), "w", encoding="utf-8"))
    print("低門檻新 crack 候選 %d 個（conf ≥ %.2f）；前 20：" % (len(cands), conf))
    for c in cands[:20]:
        print("   %s conf %.3f %s" % (c["k"].split("/")[-1][:-4], c["conf"], "（同圖已有 crack）" if c["img_has_crack"] else ""))
    tiles = []
    for c in cands[:32]:
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *c["k"].split("/")), np.uint8), cv2.IMREAD_COLOR)
        p = np.array(c["points"], np.float32); x0, y0 = p.min(0); x1, y1 = p.max(0); w, h = x1 - x0, y1 - y0
        X0, Y0 = int(max(0, x0 - 0.6 * w)), int(max(0, y0 - 0.6 * h)); X1, Y1 = int(min(img.shape[1], x1 + 0.6 * w)), int(min(img.shape[0], y1 + 0.6 * h))
        cr = img[Y0:Y1, X0:X1].copy(); cv2.polylines(cr, [(p - [X0, Y0]).astype(np.int32)], True, (0, 0, 255), 2)
        cr = cv2.resize(cr, (200, 200))
        full = img.copy(); cv2.polylines(full, [p.astype(np.int32)], True, (0, 0, 255), 8); full = cv2.resize(full, (356, 200))
        t = np.hstack([cr, full]); cv2.putText(t, "%s %.2f" % (c["k"][-8:-4], c["conf"]), (4, 194), 0, 0.5, (0, 255, 255), 1)
        tiles.append(t)
    for s in range(0, len(tiles), 8):
        T = tiles[s:s + 8] + [np.zeros_like(tiles[0])] * (8 - len(tiles[s:s + 8]))
        cv2.imencode(".jpg", np.vstack([np.hstack(T[i:i + 2]) for i in range(0, 8, 2)]))[1].tofile(
            os.path.join(HERE, "tools", "crack_lowthr_%d.jpg" % (s // 8)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("run", "EO"), float(o.get("conf", 0.05)))
