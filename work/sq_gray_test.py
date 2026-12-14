# -*- coding: utf-8 -*-
"""12/1 晚 主線：灰階測試 IR 上有沒有方框標記？（sq_marker.find_squares + 灰階版後處理）和現行灰階 hotspot 的關係。只讀。"""
import json, os
import numpy as np
import cv2
from sq_marker import find_squares
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
col = {k for k, v in d.items() if any(o.get("color") for o in v)}
S = json.load(open(os.path.join(ROOT, "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45.json"), encoding="utf-8"))
gray = sorted(k for k in S if "/IR/" in k and k not in col)
st = {"hotspot": [0, 0], "solar_panel": [0, 0]}; ex = []
for k in gray:
    im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    good = []
    for cx, cy, w, _, sc in find_squares(im, thr=10):
        x0, y0, s = int(round(cx - w / 2)), int(round(cy - w / 2)), int(w)
        win = g[max(y0 - 2, 0):y0 + s + 2, max(x0 - 2, 0):x0 + s + 2]; inner = g[y0 + 2:y0 + s - 2, x0 + 2:x0 + s - 2]
        if inner.size and (win < 20).mean() <= 0.05 and inner.mean() - np.median(win) >= 10:
            good.append((cx, cy))
    for o in S[k]:
        if o["label"] not in st: continue
        poly = np.asarray(o["points"], np.float32)
        h = any(cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in good)
        st[o["label"]][0] += h; st[o["label"]][1] += 1
        if h and len(ex) < 20: ex.append((k.split("/")[-1], o["label"]))
print("灰階測試 %d 張：hotspot 有方框 %d/%d、solar 有方框 %d/%d" % (len(gray), *st["hotspot"], *st["solar_panel"]))
print(ex)
