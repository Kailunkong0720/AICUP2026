# -*- coding: utf-8 -*-
"""[fork-2] 兩個上傳檔的 EO 框比較（11/26，YOLO26-L 檢查用；只讀）。
同 fork-3 11/25 對 YOLO26m 做的檢查：非 EO 是否相同、EO solar / crack 數、外框 IoU 配對（貪婪、≥ 0.1 才算配到）、
IoU < 0.9 的數量、「吞」（cand 一個框蓋住 base ≥ 2 個框各 > 50%）與「拆」（base 一個框蓋住 cand ≥ 2 個框各 > 50%），依張數列出。
用法：python fork2_eo_compare.py cand=<檔> [base=FINAL_submission_AUTO_OBBT_EOP_FF26.json]
"""
import collections, json, os, sys
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def covers(G, H):
    """G 的每個框蓋住幾個 H 的框（各 > 50% 面積在 G 內）"""
    t = STRtree(H); out = []
    for g in G:
        n = sum(1 for j in t.query(g) if g.intersection(H[j]).area > 0.5 * H[j].area)
        out.append(n)
    return out


def main(cand, base):
    L = lambda p: json.load(open(os.path.join(ROOT, p), encoding="utf-8"))
    A, B = L(base), L(cand)
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    non_eo_diff = sum(1 for k in A if K[k] != "EO" and A[k] != B.get(k))
    cnt = collections.Counter(); ious = []; per = collections.Counter(); merge = collections.Counter(); split = collections.Counter()
    for k in sorted(A):
        if K[k] != "EO":
            continue
        for lab in ("solar_panel", "crack"):
            cnt["base " + lab] += sum(o["label"] == lab for o in A[k]); cnt["cand " + lab] += sum(o["label"] == lab for o in B[k])
        if A[k] == B[k]:
            continue
        PA = [poly(o["points"]) for o in A[k] if o["label"] == "solar_panel"]
        PB = [poly(o["points"]) for o in B[k] if o["label"] == "solar_panel"]
        if not PA or not PB:
            continue
        tB = STRtree(PB); pairs = []
        for i, a in enumerate(PA):
            for j in tB.query(a):
                inter = a.intersection(PB[j]).area
                if inter > 0:
                    pairs.append((inter / (a.area + PB[j].area - inter), i, j))
        pairs.sort(reverse=True); ua, ub = set(), set()
        for v, i, j in pairs:
            if v < 0.1 or i in ua or j in ub:
                continue
            ua.add(i); ub.add(j); ious.append(v)
            if v < 0.9:
                per[k] += 1
        m = sum(1 for n in covers(PB, PA) if n >= 2); s = sum(1 for n in covers(PA, PB) if n >= 2)
        if m:
            merge[k] += m
        if s:
            split[k] += s
    ious = np.array(ious)
    print("%s vs %s" % (cand, base))
    print("非 EO 不同的影像 %d｜%s" % (non_eo_diff, dict(cnt)))
    print("EO 配對 %d：IoU 平均 %.4f、中位 %.4f、< 0.9 共 %d（%d 張）" % (len(ious), ious.mean(), np.median(ious), (ious < 0.9).sum(), len(per)))
    print("吞（cand 一框蓋 base ≥ 2 框）%d 個 / %d 張：%s" % (sum(merge.values()), len(merge), [(k.split("/")[-1], v) for k, v in merge.most_common(15)]))
    print("拆（base 一框蓋 cand ≥ 2 框）%d 個 / %d 張：%s" % (sum(split.values()), len(split), [(k.split("/")[-1], v) for k, v in split.most_common(15)]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["cand"], o.get("base", "FINAL_submission_AUTO_OBBT_EOP_FF26.json"))
