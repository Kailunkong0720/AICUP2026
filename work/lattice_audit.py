# -*- coding: utf-8 -*-
"""格子尺寸一致性稽核（11/17 晚；grid2 證實「雙片框拆開」在 Public 有效）。
每張圖、每個 solar_panel 框和最近 6 片正常框（4 點、矩形度 ≥ .9）比：
  double：面積 1.7～2.4 倍、矩形度 ≥ .85，且一邊約 2 倍、另一邊約 1 倍（≈ 兩片並排）
  half  ：面積 0.35～0.65 倍，且和某個相鄰框（也是 half）的聯集外接矩形 ≈ 一片（0.8～1.25 倍）
  hole  ：正常框 ± 行 / 列向量得到的格子，重心不在任何框內、和所有框重疊 < 15%、框內 ≥ 85% 前景、且不超出影像太多
只讀不改；輸出 lattice_audit.json。
用法：python lattice_audit.py [file=FINAL_submission_cf2_grid2.json]
"""
import collections, json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon, Point, box
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from grid_smooth import order
from edge_share import pairs_of


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def sides(g):
    r = np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]
    a, b = np.linalg.norm(r[1] - r[0]), np.linalg.norm(r[2] - r[1])
    return min(a, b), max(a, b)


def main(fn):
    S = json.load(open(os.path.join(ROOT, fn), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    out = []; cnt = collections.Counter()
    for k, objs in S.items():
        W, H = (1920, 1080) if "/EO/" in k else (640, 512)
        P = [poly(o["points"]) for o in objs]
        sol = [i for i, o in enumerate(objs) if o["label"] == "solar_panel" and P[i].area > 0]
        good = [i for i in sol if len(objs[i]["points"]) == 4 and rectness(P[i]) >= 0.9]
        if len(good) < 4:
            continue
        GC = np.array([P[i].centroid.coords[0] for i in good])
        tree = STRtree(P)
        img = None
        for i in sol:
            c = np.array(P[i].centroid.coords[0])
            nb = [good[x] for x in np.argsort(((GC - c) ** 2).sum(1)) if good[x] != i][:6]
            ma = float(np.median([P[x].area for x in nb]))
            ns = np.median([sides(P[x]) for x in nb], 0)
            r = P[i].area / ma
            if 1.7 <= r <= 2.4 and rectness(P[i]) >= 0.85:
                s = sides(P[i])
                if (abs(s[1] / ns[1] - 1) < 0.2 and abs(s[0] / (2 * ns[0]) - 1) < 0.2) or (abs(s[0] / ns[1] - 1) < 0.2 and abs(s[1] / (2 * ns[0]) - 1) < 0.25) \
                        or (abs(s[0] / ns[0] - 1) < 0.2 and abs(s[1] / (2 * ns[1]) - 1) < 0.2):
                    out.append(dict(key=k, kind=kinds[k], type="double", j=i, ratio=round(r, 2))); cnt[(kinds[k], "double")] += 1
            elif 0.35 <= r <= 0.65:
                for jj in tree.query(P[i].buffer(2)):
                    jj = int(jj)
                    if jj == i or jj not in sol or not (0.35 <= P[jj].area / ma <= 0.65):
                        continue
                    u = P[i].union(P[jj]).minimum_rotated_rectangle.area / ma
                    if 0.8 <= u <= 1.25 and jj > i:
                        out.append(dict(key=k, kind=kinds[k], type="half", j=i, j2=jj, ratio=round(u, 2))); cnt[(kinds[k], "half")] += 1
        # hole：格子候選
        Qs = np.array([order(objs[i]["points"]) for i in good])
        vec = collections.defaultdict(dict)
        for a, b, t in pairs_of(Qs):
            vec[a].setdefault(t, Qs[b].mean(0) - Qs[a].mean(0))
        seen = []
        for a in range(len(Qs)):
            for t, v in vec[a].items():
                for sgn in (1, -1):
                    q = Qs[a] + sgn * v
                    g = Polygon(q)
                    if not g.is_valid or g.area <= 0:
                        continue
                    c = g.centroid
                    if any(P[x].contains(c) for x in tree.query(c)):
                        continue
                    gi = g.intersection(box(0, 0, W, H))
                    if gi.area < 0.6 * g.area:
                        continue
                    if any(gi.intersection(P[x]).area > 0.15 * gi.area for x in tree.query(gi)):
                        continue
                    if any(np.linalg.norm(np.array(c.coords[0]) - s) < 0.3 * np.sqrt(g.area) for s in seen):
                        continue
                    if img is None:
                        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_GRAYSCALE)
                    m = np.zeros(img.shape, np.uint8); cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
                    fgf = float(((img > 12) & (m > 0)).sum() / max(m.sum(), 1))
                    if fgf >= 0.85 * gi.area / g.area:
                        seen.append(np.array(c.coords[0]))
                        out.append(dict(key=k, kind=kinds[k], type="hole", cell=[[round(float(x), 1), round(float(y), 1)] for x, y in q], fg=round(fgf, 2)))
                        cnt[(kinds[k], "hole")] += 1
    for kk in sorted(cnt):
        print(kk, cnt[kk])
    json.dump(out, open(os.path.join(HERE, "lattice_audit.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("file", "FINAL_submission_cf2_grid2.json"))
