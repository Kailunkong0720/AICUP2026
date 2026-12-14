# -*- coding: utf-8 -*-
"""亂框全面掃描（11/17，使用者指出 test_553 / test_602 的五邊形、六邊形框和月牙碎片）。
GT 幾乎全是 4 點四邊形，所以以「形狀」為準（不看大小）：
  - 凹多邊形（面積 / 凸包面積 < 0.97）
  - 矩形度低（面積 / 最小外接矩形面積 < 0.85）
  - 點數 > 4，且不是裁切造成的（裁切只會在影像邊上多出頂點）
  - 橫跨多片：和 ≥ 2 個其他框各重疊 > 自己面積 15%
每個可疑框再算「被其他正常框蓋住的比例」：≥ 0.8 → 多出來的重複框（刪掉不會漏）；< 0.8 → 底下有沒框到的面板（要補框）。
用法：python garble_scan.py [file=FINAL_submission_IRsp3_clip_cf2.json]  → garble_cases.json
"""
import collections, json, os, sys
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(fn):
    S = json.load(open(os.path.join(ROOT, fn), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    cases = []; cnt = collections.Counter(); imgs = collections.defaultdict(set)
    for k, objs in S.items():
        W, H = (1920, 1080) if "/EO/" in k else (640, 512)
        P = []
        for o in objs:
            g = Polygon(o["points"]); P.append(g if g.is_valid else g.buffer(0))
        bad = {}
        for j, (o, g) in enumerate(zip(objs, P)):
            if g.area <= 0:
                continue
            pts = o["points"]
            inner = [p for p in pts if min(p[0], p[1], W - p[0], H - p[1]) > 0.5]
            why = []
            if g.area / g.convex_hull.area < 0.97:
                why.append("concave")
            if g.area / g.minimum_rotated_rectangle.area < 0.85:
                why.append("rect<.85")
            if len(pts) > 4 and len(inner) > 4:
                why.append("pts%d" % len(pts))
            ov = [g.intersection(q).area / g.area for i, q in enumerate(P) if i != j and q.area > 0 and g.intersects(q)]
            if sum(v > 0.15 for v in ov) >= 2:
                why.append("spans%d" % sum(v > 0.15 for v in ov))
            if why:
                bad[j] = why
        for j, why in bad.items():
            others = [q for i, q in enumerate(P) if i != j and i not in bad and q.area > 0]
            cov = P[j].intersection(unary_union(others)).area / P[j].area if others else 0.0
            cases.append(dict(key=k, j=j, kind=kinds[k], label=objs[j]["label"], why=why, cover=round(cov, 3)))
            cnt[(kinds[k], "covered" if cov >= 0.8 else "uncovered")] += 1
            imgs[kinds[k]].add(k)
    for kk in sorted(cnt):
        print(kk, cnt[kk])
    print({k: len(v) for k, v in imgs.items()})
    why_c = collections.Counter(w.rstrip("0123456789") for c in cases for w in c["why"])
    print(why_c)
    json.dump(cases, open(os.path.join(HERE, "garble_cases.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("file", "FINAL_submission_IRsp3_clip_cf2.json"))
