# -*- coding: utf-8 -*-
"""11/14：沒看過的場地上，列 / 行共線平滑有沒有用？
11/5 grid_smooth 在「看過的場地」留出圖變差（模型誤差已接近標註雜訊）。但測試集是新場地（彩色全是密集陣列），
模型誤差大很多（IR G02：看過 .974、沒看過 .924），結構先驗可能從有害變成有利。
做法：灰階 IR 留出圖，分 G02（密集）與其他；四角模型 _sp（看過 G02）、_spxG02 / _xG02（沒看過 G02）；
每個模型輸出再做 lam 0.5 / 1.0 / tol 0.75 平滑，官方 TIoU + IoU 尾巴。
用法：python unseen_smooth.py [tags=_sp,_spxG02,_xG02]
"""
import collections, os, pickle, sys
import numpy as np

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
from grid_smooth import smooth, f1


def main(tags):
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.groups()
    nets = {t: Q.load_net("IR", t) for t in tags}
    acc = collections.defaultdict(lambda: np.zeros(4))
    tail = collections.defaultdict(collections.Counter)
    names = ["base"] + ["%s %s" % (t, v) for t in tags for v in ("raw", "lam.5", "lam1", "lam1tol.75")]
    for (m, i), objs in sorted(raw.items()):
        if m != "IR":
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "IR")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        if not o0:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg"))
        f = fg(img, o0, "IR"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, 640, 512); f, _ = fix_image(f)
        base = [o["points"] for o in f]
        G = [M.to_poly(x) for x in load_gt("IR", i)]
        g = grp.get(i, "?")
        kind = ("G02" if g == "G02" else "other_dense") if short_side(o0) < 40 else "close"
        V = {"base": base}
        for t, n in nets.items():
            ref = [r.tolist() for r in Q.refine(n, img, base, iters=1)]
            V[t + " raw"] = ref
            V[t + " lam.5"] = smooth(ref, .5)[0]
            V[t + " lam1"] = smooth(ref, 1.0)[0]
            V[t + " lam1tol.75"] = smooth(ref, 1.0, .75)[0]
        for nm, pl in V.items():
            P = [M.to_poly(p) for p in pl]
            r, s = M.tiou_image(P, G)
            acc[(kind, nm)] += [r, s, len(G), len(P)]
            if nm.endswith(" raw") or nm.endswith(" lam1"):
                for gg in G:
                    best = max((M.inter_area(p, gg), k) for k, p in enumerate(P)) if P else (0, -1)
                    iou = M.iou_from(P[best[1]], gg, best[0]) if best[0] > 0 else 0
                    tail[(kind, nm)]["<.90" if iou < .9 else "<.95" if iou < .95 else ">=.95"] += 1
    for kind in ("G02", "other_dense", "close"):
        print("== %s" % kind)
        for nm in names:
            if (kind, nm) in acc:
                print("   %-22s %.4f   %s" % (nm, f1(acc[(kind, nm)]), dict(tail.get((kind, nm), {}))))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("tags", "_sp,_spxG02,_xG02").split(","))
