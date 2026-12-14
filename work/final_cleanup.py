# -*- coding: utf-8 -*-
"""最終檔清理（12/1；fork 稽核發現 EO 右邊緣 3 組重複 solar 框、IR test_143 一個框超出影像上緣）。全自動規則，不指定影像：
  1. 裁切：所有外框 ∩ 影像矩形（同 clip_build.py；完全在影像內的物件一個位元都不動）
  2. 去重：同一張圖、同類別（solar_panel–solar_panel 或 hotspot–hotspot）兩個框 IoU ≥ thr（預設 0.95）→ 刪掉後出現的那個
     （重複框在官方算法裡只能配到同一個 GT，另一個是純誤報；thr 0.95 只抓幾乎完全重疊的框）
用法：python final_cleanup.py base=<提交檔> out=<輸出> [thr=0.95]
"""
import collections, hashlib, json, os, sys
from shapely.geometry import Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def main(base, out, thr=0.95):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    st = collections.Counter(); log = []
    for k, objs in S.items():
        W, H = (1920, 1080) if "/EO/" in k else (640, 512)
        B = box(0, 0, W, H)
        for j, o in enumerate(objs):
            if all(0 <= x <= W and 0 <= y <= H for x, y in o["points"]):
                continue
            q = poly(o["points"]).intersection(B)
            if q.geom_type != "Polygon" or q.area <= 0:
                continue
            objs[j] = dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in list(q.exterior.coords)[:-1]])
            st["裁切"] += 1; log.append("clip %s#%d" % (k.split("/")[-1], j))
        G = [poly(o["points"]) for o in objs]; drop = set()
        for a in range(len(objs)):
            if a in drop or objs[a]["label"] not in ("solar_panel", "hotspot"):
                continue
            for b in range(a + 1, len(objs)):
                if b in drop or objs[b]["label"] != objs[a]["label"] or not G[a].intersects(G[b]):
                    continue
                inter = G[a].intersection(G[b]).area
                if inter / max(G[a].union(G[b]).area, 1e-9) >= thr:
                    drop.add(b); st["去重 " + objs[b]["label"]] += 1; log.append("dup %s#%d≈#%d" % (k.split("/")[-1], b, a))
        if drop:
            S[k] = [o for j, o in enumerate(objs) if j not in drop]
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st)); print(log)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], float(o.get("thr", 0.95)))
