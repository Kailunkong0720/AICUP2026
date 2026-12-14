# -*- coding: utf-8 -*-
"""灰階 hotspot 分類器：用「四角點修正後的外框」切圖，分數會不會更準？（11/4）
分類器是用 GT 外框切圖訓練的；測試時切圖來自預測外框。修正後的外框更接近 GT → 切圖更像訓練資料。
驗證：104 張留出圖中屬於 fold 0/1/2 的 91 張（fold 3 沒有 hotspot），各用「排除該 fold 訓練」的 4 個分類器
（of{k}_sw_lr1aug_s0/s1 + of{k}_sw_cslr1_s0/s1，= 測試用 hot_gbest8 的同一配方）平均機率。
比較三種切圖：正式流程外框（base）、四角點修正後（ref，128+192 兩模型平均，同最終檔）、GT 外框（上限）。
指標（每個 fold）：AUC、AP、每圖第 1 名命中率、全域取前 N 名（N = 該 fold GT hotspot 數）的命中數。
用法：python hot_crop_val.py
"""
import os, sys, json, pickle, csv, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from geom_fg_refine_val import poly_v2, THR
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
from ovfix_val import fg
import hotspot_cls as H
import quad_refine as Q
from shapely.geometry import Polygon


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def iou(a, b):
    i = a.intersection(b).area
    return i / (a.area + b.area - i + 1e-9)


def ap(y, s):
    o = np.argsort(-s); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def main():
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    fold_of = {i: int(k) for k, ids in folds.items() for i in ids}
    val = open(os.path.join(HERE, "val_ids.txt")).read().split()
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.load_groups("IR", ",_s192")
    panels = []          # (fold, image, variant, poly, label, stats_key)
    imgs = {}
    for i in val:
        k = fold_of.get(i)
        if k not in (0, 1, 2) or ("IR", i) not in raw:
            continue
        objs = raw[("IR", i)]
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "IR")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg"))
        f = fg(img, o0, "IR"); d, _ = artifacts(f); f = [o for kk, o in enumerate(f) if kk not in d]
        f, _ = merge_image(f, 640, 512); f, _ = fix_image(f)
        base = [np.asarray(o["points"], np.float64) for o in f]
        ref = Q.refine_groups(grp, img, base)
        gt = json.load(open(os.path.join(Q.TRAIN, "IR", "label", i + ".json"), encoding="utf-8"))["shapes"]
        G = [(P(s["points"]), 1 if s["label"] == "hotspot" else 0, np.asarray(s["points"], np.float64)) for s in gt if len(s["points"]) >= 3]
        imgs[i] = H.read_gray(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg"))
        # 預測外框配對 GT（IoU ≥ 0.5）取標籤；base 與 ref 用同一配對（ref 由 base 修正而來，一一對應）
        for j, b in enumerate(base):
            q = P(b)
            best = max(range(len(G)), key=lambda t: iou(q, G[t][0])) if G else None
            if best is None or iou(q, G[best][0]) < 0.5:
                continue
            panels.append((k, i, "base", b, G[best][1], j))
            panels.append((k, i, "ref", ref[j], G[best][1], j))
        for t, (_, lab, pts) in enumerate(G):
            panels.append((k, i, "gt", pts, lab, t))
    print("影像 %d 張；fold 0/1/2 的 hotspot（GT）數：%s" % (len(imgs), dict(collections.Counter(p[0] for p in panels if p[2] == "gt" and p[4]))), flush=True)
    # 每張圖每種外框的亮度統計（同一張圖所有面板）
    stats = {}
    for (k, i, v) in {(p[0], p[1], p[2]) for p in panels}:
        polys = [p[3] for p in panels if p[1] == i and p[2] == v]
        stats[(i, v)] = H.image_stats(imgs[i], polys)
    score = collections.defaultdict(list)
    for k in (0, 1, 2):
        for name in ("of%d_sw_lr1aug_s0" % k, "of%d_sw_lr1aug_s1" % k, "of%d_sw_cslr1_s0" % k, "of%d_sw_cslr1_s1" % k):
            m = H.load_classifier(name)
            sel = [n for n, p in enumerate(panels) if p[0] == k]
            X = np.stack([H.make_input(imgs[panels[n][1]], panels[n][3], *stats[(panels[n][1], panels[n][2])]) for n in sel])
            s = H.predict(m, X)
            for n, v in zip(sel, s):
                score[n].append(float(v))
            del m
    S = np.array([np.mean(score[n]) for n in range(len(panels))])
    print("%-6s %-5s %7s %7s %10s %12s" % ("fold", "切圖", "AUC", "AP", "每圖第1名", "前N名命中"))
    for k in (0, 1, 2, "all"):
        for v in ("base", "ref", "gt"):
            idx = [n for n, p in enumerate(panels) if p[2] == v and (k == "all" or p[0] == k)]
            y = np.array([panels[n][4] for n in idx]); s = S[idx]
            by = collections.defaultdict(list)
            for n in idx:
                by[panels[n][1]].append(n)
            withpos = [im for im, ns in by.items() if any(panels[n][4] for n in ns)]
            top1 = np.mean([panels[max(by[im], key=lambda n: S[n])][4] for im in withpos]) if withpos else float("nan")
            N = int(y.sum()); hits = int(y[np.argsort(-s)[:N]].sum()) if N else 0
            print("%-6s %-5s %7.4f %7.4f %10.3f %8d / %d" % (k, v, auc(y, s), ap(y, s), top1, hits, N))


if __name__ == "__main__":
    main()
