# -*- coding: utf-8 -*-
"""12/1 主線：小方框第 1 版後處理（sq_marker_hits.json → sq_marker_hits_f.json；SQ13 用的方框清單）。全自動規則，不指定影像。
原本是主線在終端機執行的臨時程式，12/1 晚由 fork 依主線描述寫成檔案以便重現（輸出需和原 sq_marker_hits_f.json 逐位元相同）。
每個候選 [cx, cy, w, h, 分數]（g = 灰階 float32）：
  x0, y0 = round(cx − w/2), round(cy − w/2)；s = int(w)
  win   = g[max(y0−2, 0) : y0+s+2, max(x0−2, 0) : x0+s+2]（框外擴 2 px）
  inner = g[y0+2 : y0+s−2, x0+2 : x0+s−2]
  ring  = 四邊 1 px：g[y0, x0:x0+s]、g[y0+s−1, x0:x0+s]、g[y0:y0+s, x0]、g[y0:y0+s, x0+s−1] 串接
  保留：(win < 50) 的比例 ≤ 0.05（沒有黑色暗縫）且 inner 平均 ≥ 225 且 inner 平均 − median(ring) ≥ 15
用法：python sq_filter1.py [hits=sq_marker_hits.json] [out=sq_marker_hits_f.json]
"""
import json, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def keep(g, cx, cy, w):
    x0, y0 = round(cx - w / 2), round(cy - w / 2); s = int(w)
    win = g[max(y0 - 2, 0):y0 + s + 2, max(x0 - 2, 0):x0 + s + 2]
    inner = g[y0 + 2:y0 + s - 2, x0 + 2:x0 + s - 2]
    ring = np.concatenate([g[y0, x0:x0 + s], g[y0 + s - 1, x0:x0 + s], g[y0:y0 + s, x0], g[y0:y0 + s, x0 + s - 1]])
    return (win < 50).mean() <= 0.05 and inner.mean() >= 225 and inner.mean() - np.median(ring) >= 15


def main(hits="sq_marker_hits.json", out="sq_marker_hits_f.json"):
    H = json.load(open(os.path.join(HERE, hits)))
    res = {}
    for k, hs in H.items():
        if not hs:
            res[k] = []
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        res[k] = [h for h in hs if keep(g, h[0], h[1], h[2])]
    json.dump(res, open(os.path.join(HERE, out), "w"))
    print("方框 %d → 保留 %d → %s" % (sum(len(v) for v in H.values()), sum(len(v) for v in res.values()), out))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("hits", "sq_marker_hits.json"), o.get("out", "sq_marker_hits_f.json"))
