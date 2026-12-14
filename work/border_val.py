# -*- coding: utf-8 -*-
"""11/14：裁到影像內在排行榜 solar +0.00028（比留出驗證大很多）→ 影像邊界的規則值得再看。
留出圖（三尺寸學生輸出）：GT 碰到影像邊的頂點離邊多遠？預測離邊多遠？
變體：裁切；裁切 + 頂點離邊 < t px 就貼到邊上（t = 1, 2, 3, 5）。官方 TIoU，依 EO / IR 近拍 / IR 密集。
用法：python border_val.py
"""
import collections, os, pickle, sys
import numpy as np
from shapely.geometry import Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import quad_refine as Q
import official_metric as M
from geom_fg_refine_val import poly_v2, THR, load_gt
from build_fg_refined_submission import short_side
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
from ovfix_val import fg
from grid_smooth import f1


def clip(p, W, H):
    P = Polygon(p); P = P if P.is_valid else P.buffer(0)
    q = P.intersection(box(0, 0, W, H))
    return [list(c) for c in q.exterior.coords[:-1]] if q.geom_type == "Polygon" and q.area > 0 else p


def snap(p, W, H, t):
    q = []
    for x, y in p:
        x = 0.0 if x < t else (W if x > W - t else x)
        y = 0.0 if y < t else (H if y > H - t else y)
        q.append([x, y])
    return q


def main(tags=("_sp", "_s192sp", "_s256sp")):
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    acc = collections.defaultdict(lambda: np.zeros(4))
    gtd = collections.defaultdict(list); prd = collections.defaultdict(list)
    for mod in ("EO", "IR"):
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        nets = [Q.load_net(mod, t) for t in tags]
        for (m, i), objs in sorted(raw.items()):
            if m != mod:
                continue
            o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
            o0 = [o for o in o0 if o["points"]]
            if not o0:
                continue
            img = Q.imread(os.path.join(Q.TRAIN, mod, "image", i + ".jpg"))
            f = fg(img, o0, mod); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
            f, _ = merge_image(f, W, H); f, _ = fix_image(f)
            kind = "EO" if mod == "EO" else ("IR_dense" if short_side(o0) < 40 else "IR_close")
            base = [o["points"] for o in f]
            refs = [Q.refine(n, img, base, iters=1) for n in nets]
            pol = [(sum(r[k] for r in refs) / len(refs)).tolist() for k in range(len(base))]
            Graw = load_gt(mod, i); G = [M.to_poly(g) for g in Graw]
            for g in Graw:                       # GT 頂點離最近影像邊的距離（只看 < 8 px 的）
                for x, y in g:
                    dd = min(x, y, W - x, H - y)
                    if dd < 8:
                        gtd[kind].append(round(dd, 2))
            for p in pol:
                for x, y in p:
                    dd = min(x, y, W - x, H - y)
                    if dd < 8:
                        prd[kind].append(round(dd, 2))
            V = {"orig": pol, "clip": [clip(p, W, H) for p in pol]}
            for t in (1, 2, 3, 5):
                V["clip+snap%d" % t] = [clip(snap(p, W, H, t), W, H) for p in pol]
            for nm, pl in V.items():
                P = [M.to_poly(p) for p in pl]
                r, s = M.tiou_image(P, G)
                acc[(kind, nm)] += [r, s, len(G), len(P)]
    for kind in ("EO", "IR_close", "IR_dense"):
        g = np.array(gtd[kind]); p = np.array(prd[kind])
        print("== %s  GT 近邊頂點 %d（=0: %d, <0.5: %d, <1: %d）；預測近邊頂點 %d（<0: %d, 0~0.5: %d, 0.5~2: %d, 2~5: %d）" % (
            kind, len(g), (g == 0).sum(), (g < .5).sum(), (g < 1).sum(), len(p), (p < 0).sum(), ((p >= 0) & (p < .5)).sum(),
            ((p >= .5) & (p < 2)).sum(), ((p >= 2) & (p < 5)).sum()))
        b0 = f1(acc[(kind, "orig")])
        print("   " + "  ".join("%s %.5f(%+.5f)" % (nm, f1(acc[(kind, nm)]), f1(acc[(kind, nm)]) - b0)
                                for nm in ("orig", "clip", "clip+snap1", "clip+snap2", "clip+snap3", "clip+snap5")))


if __name__ == "__main__":
    main()
