# -*- coding: utf-8 -*-
"""用新的彩色外框重新評分 hotspot（11/6）。
palette-DG（hot_pdg，排行榜驗證過有新資訊）的切圖是舊外框切的。彩色外框改了之後，切圖位置和灰階訓練時的「整片面板」更一致，分數可能更準。
灰階上做過類似的事沒有幫助（G04 AP 0.750 → 0.751），但彩色面板小、舊外框誤差較大，值得單獨驗證。
評分用的外框：每片彩色面板 j 對到最終檔的物件（最大 IoU）；對不到的沿用舊外框。
用法：
  python color_rescore.py score [base=FINAL_submission_colqS.json] [out=side_color_pdg_new.json]
  python color_rescore.py eval  [side=side_color_pdg_new.json]    和舊 hot_pdg 比：相關、已知面板 AUC、換片篩選
"""
import json, os, sys
import numpy as np
import torch
from shapely.geometry import Polygon
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODEX = [__import__("ext_path").dev(r"D:\codextaiyang\models\pv_palette_dg\pv_palette_dg_all_s%d.pt") % s for s in (23, 47, 71)]
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"


def P(p):
    x = Polygon(p)
    return x if x.is_valid else x.buffer(0)


def run_score(base, out):
    import color_pu as CP
    H.set_crop(64, 96); H.set_margin(0)
    I = CP.base_info(); by, d = I["by"], I["d"]
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    ms = []
    for f in CODEX:
        m = H.build_model(ARCH); m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)); ms.append(m.to("cuda" if torch.cuda.is_available() else "cpu").eval())
    res, moved, unmatched = {}, [], 0
    for k, js in by.items():
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        allj = [j for j, o in enumerate(d[k]) if o.get("color")]
        med, std = H.image_stats(gray, [d[k][j]["points"] for j in allj])
        Q_ = [P(o["points"]) for o in S[k]]; C = np.array([[q.centroid.x, q.centroid.y] for q in Q_]) if Q_ else np.zeros((0, 2))
        polys = []
        for j in js:
            a = P(d[k][j]["points"]); best, bi = 0.0, -1
            if len(C):
                for t in np.argsort(np.linalg.norm(C - [a.centroid.x, a.centroid.y], axis=1))[:5]:
                    x = a.intersection(Q_[t]).area; u = a.area + Q_[t].area - x
                    if u > 0 and x / u > best:
                        best, bi = x / u, int(t)
            if best >= .6:
                polys.append(S[k][bi]["points"]); moved.append(best)
            else:
                polys.append(d[k][j]["points"]); unmatched += 1
        X = np.stack([H.make_input(gray, p, med, std) for p in polys])
        with torch.no_grad():
            Pp = np.mean([H.predict(m, X) for m in ms], 0)
        for j, s in zip(js, Pp):
            res["%s|%d" % (k, j)] = round(float(s), 6)
    json.dump(res, open(os.path.join(HERE, out), "w", encoding="utf-8"))
    print("評分 %d 片；外框對到 %d（新舊 IoU 平均 %.4f）、對不到 %d → %s" % (len(res), len(moved), np.mean(moved), unmatched, out))


def run_eval(side):
    import color_pu as CP
    from hotspot_cls import auc
    I = CP.base_info(); keys, mrank, d = I["keys"], I["mrank"], I["d"]
    idx = {kj: n for n, kj in enumerate(keys)}
    v = json.load(open(os.path.join(HERE, side), encoding="utf-8"))
    new = np.array([v["%s|%d" % kj] for kj in keys]); old = np.array([d[k][j]["hot_pdg"] for k, j in keys], float)
    kf = set().union(*[f for f, _ in I["groups"].values()]); kt = set().union(*[t for _, t in I["groups"].values()])
    lab = kt ^ kf
    r = CP.rank01
    print("新舊 hot_pdg 排名相關 %.4f；名次 600～1400 內 %.4f" % (np.corrcoef(r(new), r(old))[0, 1], np.corrcoef(r(new)[(mrank >= 600) & (mrank <= 1400)], r(old)[(mrank >= 600) & (mrank <= 1400)])[0, 1]))
    for nm, x in (("舊外框", old), ("新外框", new)):
        row = []
        for lo, hi in ((600, 1400), (790, 1400)):
            jj = [idx[z] for z in lab if z in idx and lo <= mrank[idx[z]] <= hi]
            yy = np.array([keys[i] in kt for i in jj], int); row.append("%.3f" % auc(yy, x[jj]))
        for g, (F_, T_) in I["groups"].items():
            jj = [idx[z] for z in (F_ ^ T_) if z in idx]
            yy = np.array([keys[i] in T_ for i in jj], int)
            row.append("%s %.3f" % (g, auc(yy, x[jj])) if 0 < yy.sum() < len(yy) else "%s -" % g)
        print("%-6s %s" % (nm, "  ".join(row)))
    rnd = []
    for sd in range(20):
        sw = CP.swap_screen(I, np.random.RandomState(sd).rand(len(keys)))
        a, b = {x for _, x in sw}, {x for x, _ in sw}; rnd.append((len(a & kf), len(a & kt), len(b & kt), len(b & kf)))
    q = np.mean(rnd, 0); print("隨機×20 淨 TP %+.1f" % (.1 * q[0] + .45 * q[1] - .45 * q[2] - .1 * q[3]))
    for nm, x in (("舊外框", old), ("新外框", new)):
        sw = CP.swap_screen(I, x); a, b = {z for _, z in sw}, {z for z, _ in sw}
        net = .1 * len(a & kf) + .45 * len(a & kt) - .45 * len(b & kt) - .1 * len(b & kf)
        print("%-6s 換 %2d 對：進假 %2d 進真 %2d；出真 %2d 出假 %2d｜淨 %+.1f（未知 %d 片）" % (nm, len(sw), len(a & kf), len(a & kt), len(b & kt), len(b & kf), net, 2 * len(sw) - len(a & (kf | kt)) - len(b & (kf | kt))))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "score":
        run_score(o.get("base", "FINAL_submission_colqS.json"), o.get("out", "side_color_pdg_new.json"))
    else:
        run_eval(o.get("side", "side_color_pdg_new.json"))
