# -*- coding: utf-8 -*-
"""最終檔完整性稽核（11/14，Private 防護）。只讀不改。
逐物件檢查：標籤、點數、座標有限、多邊形合法 / 自交、面積、超出影像、理由（hotspot / crack 不可空白）、
同圖重複（IoU > 0.5）與大面積重疊（交集 > 較小者 30%）、相對同圖中位面積的離群（< 0.3 倍或 > 2.2 倍）、空白影像。
依影像類別（EO / 灰階近拍 / 灰階密集 / 彩色；test_kinds.json）分組；密集灰階與多數近拍灰階只在 Private 計分。
用法：python final_audit.py [file=FINAL_submission_IRsp3.json]
"""
import collections, json, os, sys
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(fn):
    S = json.load(open(os.path.join(ROOT, fn), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    C = collections.defaultdict(collections.Counter); ex = collections.defaultdict(list)

    def flag(kind, what, k, info=""):
        C[kind][what] += 1
        if len(ex[(kind, what)]) < 6:
            ex[(kind, what)].append("%s %s" % (k.split("/")[-1], info))
    for k, objs in S.items():
        kind = kinds[k]
        W, H = (1920, 1080) if "/EO/" in k else (640, 512)
        C[kind]["img"] += 1
        if not objs:
            flag(kind, "空白影像", k)
            continue
        P = []
        for j, o in enumerate(objs):
            C[kind]["obj"] += 1
            if o.get("label") not in ("solar_panel", "hotspot", "crack"):
                flag(kind, "標籤錯", k, str(o.get("label")))
            pts = o.get("points", [])
            if len(pts) < 3 or not all(np.isfinite(v) for p in pts for v in p):
                flag(kind, "點數 / 座標錯", k, str(j)); P.append(None); continue
            if len(pts) != 4:
                C[kind]["非 4 點"] += 1
            poly = Polygon(pts)
            if not poly.is_valid:
                flag(kind, "多邊形不合法（自交）", k, str(j)); poly = poly.buffer(0)
            if poly.area < 1:
                flag(kind, "面積 < 1", k, str(j))
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            out = max(-min(xs), -min(ys), max(xs) - W, max(ys) - H)
            if out > 2:
                flag(kind, "超出影像 > 2 px", k, "%d (%.1f px)" % (j, out))
            if o["label"] in ("hotspot", "crack"):
                r = o.get("reason")
                if not isinstance(r, str) or not r.strip():
                    flag(kind, "異常理由空白", k, str(j))
            P.append(poly)
        good = [p for p in P if p is not None and p.area > 0]
        if not good:
            continue
        med = np.median([p.area for p in good])
        for j, p in enumerate(P):
            if p is None:
                continue
            if p.area < 0.3 * med:
                flag(kind, "面積 < 0.3 倍中位", k, "%d %s" % (j, objs[j]["label"]))
            elif p.area > 2.2 * med:
                flag(kind, "面積 > 2.2 倍中位", k, "%d %s" % (j, objs[j]["label"]))
        idx = [j for j, p in enumerate(P) if p is not None and p.area > 0]
        tree = STRtree([P[j] for j in idx])
        for a_, ja in enumerate(idx):
            for b_ in tree.query(P[ja]):
                jb = idx[int(b_)]
                if jb <= ja:
                    continue
                inter = P[ja].intersection(P[jb]).area
                if inter <= 0:
                    continue
                iou = inter / (P[ja].area + P[jb].area - inter)
                if iou > 0.5:
                    flag(kind, "重複框 IoU > 0.5", k, "%d/%d %s/%s IoU %.2f" % (ja, jb, objs[ja]["label"], objs[jb]["label"], iou))
                elif inter > 0.3 * min(P[ja].area, P[jb].area):
                    flag(kind, "重疊 > 較小者 30%", k, "%d/%d %.2f" % (ja, jb, inter / min(P[ja].area, P[jb].area)))
    for kind in sorted(C):
        print("== %s %s" % (kind, {x: C[kind][x] for x in ("img", "obj", "非 4 點")}))
        for what, n in sorted(C[kind].items()):
            if what in ("img", "obj", "非 4 點"):
                continue
            print("   %-18s %4d   例：%s" % (what, n, "；".join(ex[(kind, what)])))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("file", "FINAL_submission_IRsp3.json"))
