# -*- coding: utf-8 -*-
"""12/1 主線：小方框第 3 版後處理（提高召回、維持精度）。全自動規則。
方框的本質：一圈封閉暗細線；框內亮；框外「至少三邊」也亮（面板暗縫轉角有兩邊框外是黑的 → 排除；貼著面板邊的真方框只有一邊黑 → 保留）。
每個候選（sq_marker 輸出 [cx, cy, s, s, 分數]）：
  ring_k = 第 k 邊的 1 px 環（取環上與往內 1 px 兩者較暗者，容忍 JPEG 模糊）平均灰階
  inner  = 框內（內縮 2 px）平均；out_k = 第 k 邊外側 2–3 px 帶平均
  條件：inner − max_k ring_k ≥ di；#{k: out_k − ring_k ≥ do 且 out_k ≥ 120} ≥ 3
用法：python sq_filter2.py hits=sq_marker_hits_t8.json out=sq_marker_hits_f2.json [di=12] [do=10]
"""
import json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def feats(g, cx, cy, s):
    s = int(s); x0, y0 = int(round(cx - s / 2.0)), int(round(cy - s / 2.0))
    H, W = g.shape
    if x0 < 4 or y0 < 4 or x0 + s + 4 > W or y0 + s + 4 > H:
        return None
    a, b = slice(x0 + 1, x0 + s - 1), slice(y0 + 1, y0 + s - 1)
    ring = [np.minimum(g[y0, a], g[y0 + 1, a]).mean(), np.minimum(g[y0 + s - 1, a], g[y0 + s - 2, a]).mean(),
            np.minimum(g[b, x0], g[b, x0 + 1]).mean(), np.minimum(g[b, x0 + s - 1], g[b, x0 + s - 2]).mean()]
    out = [g[y0 - 3:y0 - 1, a].mean(), g[y0 + s + 1:y0 + s + 3, a].mean(), g[b, x0 - 3:x0 - 1].mean(), g[b, x0 + s + 1:x0 + s + 3].mean()]
    inner = g[y0 + 2:y0 + s - 2, x0 + 2:x0 + s - 2]
    return float(inner.mean()) if inner.size else 0.0, ring, out


def main(hits, out, di=12.0, do=10.0):
    H = json.load(open(os.path.join(HERE, hits)))
    res = {}; n0 = n1 = 0
    for k, hs in H.items():
        im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        keep = []
        for h in hs:
            n0 += 1
            f = feats(g, h[0], h[1], h[2])
            if f is None:
                continue
            inner, ring, ou = f
            if inner - max(ring) < di:
                continue
            if sum((o - r >= do and o >= 120) for o, r in zip(ou, ring)) < 3:
                continue
            keep.append(h); n1 += 1
        res[k] = keep
    json.dump(res, open(os.path.join(HERE, out), "w"))
    print("候選 %d → 保留 %d（%d 張圖）→ %s" % (n0, n1, sum(1 for v in res.values() if v), out))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["hits"], o["out"], float(o.get("di", 12)), float(o.get("do", 10)))
