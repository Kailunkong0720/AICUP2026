# -*- coding: utf-8 -*-
"""把彩色 IR 測試圖上的 hotspot 預測依機率分段畫出來，檢查誤報型態。
紅 = hot>=0.95、橘 = 0.8~0.95、青 = 0.5~0.8、細綠 = 一般面板
用法：python tools/viz_color_hot.py <輸出圖> [seed] [spot]
  第三個參數給 spot 時改看 spot_score.py 的熱斑分數（紅>=20、橘 13~20、青 9~13），
  並固定畫 test_334 / test_489 方便和分類器結果對照。
"""
import json, os, random, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
SPOT = len(sys.argv) > 3 and sys.argv[3] == "spot"
d = json.load(open(os.path.join(HERE, "preds_test_v2_2stage%s.json" % ("_spot" if SPOT else "")), encoding="utf-8"))
keys = [k for k, v in d.items() if "/IR/" in k and v and v[0].get("color") and any(o["hot"] >= 0.5 for o in v)]
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
keys = random.sample(keys, 8)
BANDS = (20, 13, 9) if SPOT else (0.95, 0.8, 0.5)
tiles = []
for k in keys:
    im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
    im = cv2.resize(im, (im.shape[1] * 2, im.shape[0] * 2))
    for o in d[k]:
        pts = (np.array(o["points"]) * 2).astype(np.int32)
        h = o["spot"] if SPOT else o["hot"]
        if h >= BANDS[0]:
            c, t = (0, 0, 255), 3
        elif h >= BANDS[1]:
            c, t = (0, 140, 255), 3
        elif h >= BANDS[2]:
            c, t = (255, 255, 0), 2
        else:
            c, t = (0, 200, 0), 1
        cv2.polylines(im, [pts], True, c, t)
    cv2.putText(im, k.split("/")[-1], (10, 40), 0, 1.2, (255, 255, 255), 2)
    tiles.append(cv2.resize(im, (640, 512)))
g = np.vstack([np.hstack(tiles[i:i + 4]) for i in (0, 4)])
cv2.imencode(".jpg", g)[1].tofile(sys.argv[1])
print(keys)
