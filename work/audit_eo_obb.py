# -*- coding: utf-8 -*-
"""EO OBB 上傳檔稽核（11/19，只讀不改）：和基準檔比較
1. 非 EO 影像是否完全相同；2. hotspot / crack 數量、每張的標記與理由是否相同；
3. EO 框數變化、無效 / 越界 / 點數異常的框、同張圖 IoU > 0.5 的重複框；4. 框面積相對於同圖中位的極端值。
用法：python audit_eo_obb.py a=FINAL_submission_AUTO_OBBT.json b=submission_AUTO_OBBT_EO.json
"""
import collections, json, os, sys
import numpy as np
from shapely.geometry import Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def main(a, b):
    A = json.load(open(os.path.join(ROOT, a), encoding="utf-8"))
    B = json.load(open(os.path.join(ROOT, b), encoding="utf-8"))
    assert set(A) == set(B), "影像集合不同"
    c = collections.Counter(); big = []
    for k in sorted(A):
        eo = "/EO/" in k
        if not eo:
            c["非 EO 相同" if A[k] == B[k] else "非 EO 不同"] += 1
            continue
        for lab in ("hotspot", "crack"):
            la = sorted(o.get("reason", "") for o in A[k] if o["label"] == lab)
            lb = sorted(o.get("reason", "") for o in B[k] if o["label"] == lab)
            c[lab + " A"] += len(la); c[lab + " B"] += len(lb)
            if la != lb:
                c[lab + " 標記/理由不同的圖"] += 1
        c["EO 框 A"] += len(A[k]); c["EO 框 B"] += len(B[k])
        c["EO 圖 框數改變"] += len(A[k]) != len(B[k])
        c["EO 圖 內容改變"] += A[k] != B[k]
        W = box(0, 0, 1920, 1080)
        P = []
        for o in B[k]:
            if len(o["points"]) < 3:
                c["點數 < 3"] += 1; continue
            g = poly(o["points"])
            if g.area <= 0:
                c["面積 0"] += 1
            if not W.buffer(1).contains(g):
                c["越界"] += 1
            P.append(g)
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                if P[i].intersects(P[j]):
                    u = P[i].union(P[j]).area
                    if u > 0 and P[i].intersection(P[j]).area / u > 0.5:
                        c["重複框（IoU > 0.5）"] += 1
        if P:
            med = np.median([g.area for g in P])
            for g in P:
                if g.area > 2.5 * med or g.area < 0.2 * med:
                    c["面積極端（>2.5× / <0.2× 中位）"] += 1
        d = len(B[k]) - len(A[k])
        if abs(d) >= 5:
            big.append((k.split("/")[-1], len(A[k]), len(B[k])))
    print(dict(c))
    print("框數變化 ≥ 5 的 EO 圖（%d 張）：%s" % (len(big), big[:30]))


if __name__ == "__main__":
    o = dict(x.split("=", 1) for x in sys.argv[1:])
    main(o.get("a", "FINAL_submission_AUTO_OBBT.json"), o.get("b", "submission_AUTO_OBBT_EO.json"))
