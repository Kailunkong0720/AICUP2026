# -*- coding: utf-8 -*-
"""把彩色測試面板依熱斑分數排序，切出指定名次範圍的面板排成一張圖，用來目視檢查。
用法：python tools/viz_top_spot.py <輸出圖> [start=0] [n=40]
"""
import json, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
opts = dict(a.split("=", 1) for a in sys.argv[2:])
start, n = int(opts.get("start", 0)), int(opts.get("n", 40))
d = json.load(open(os.path.join(HERE, "preds_test_v2_2stage_spot.json"), encoding="utf-8"))
items = sorted(((o["spot"], k, o["points"]) for k, v in d.items() for o in v if "spot" in o), reverse=True)
tiles = []
cache = {}
for s, k, pts in items[start:start + n]:
    if k not in cache:
        cache[k] = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
    img = cache[k]
    p = np.asarray(pts)
    x0, y0 = p.min(0).astype(int) - 3
    x1, y1 = p.max(0).astype(int) + 3
    c = img[max(0, y0):y1, max(0, x0):x1]
    c = cv2.resize(c, (90, 130), interpolation=cv2.INTER_NEAREST)
    cv2.putText(c, "%.0f" % s, (2, 12), 0, 0.4, (255, 255, 255), 1)
    tiles.append(c)
while len(tiles) % 10:
    tiles.append(np.zeros_like(tiles[0]))
g = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
cv2.imencode(".jpg", g)[1].tofile(sys.argv[1])
print("rank %d..%d, spot %.2f..%.2f" % (start, start + n, items[start][0], items[min(start + n, len(items)) - 1][0]))
