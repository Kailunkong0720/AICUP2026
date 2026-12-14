# -*- coding: utf-8 -*-
"""灰階 hotspot：DINOv3 凍結特徵 + 線性分類器 vs 現役 gbest8，三場地驗證（11/25 晚）。
場地同 gray_val.py：fold 0 = G02 遠拍密集、fold 1 = G04 近拍（灰階測試多為近拍，fold 1 不可變差）、fold 2 = G01/G03/G09/G08。
每個 fold：用其他兩個 fold 的灰階 + 上色視角特徵訓練邏輯迴歸，fold 內灰階評分；指標同 gray_val（AUC、AP、最佳 F1、每圖 ≤1 / ≤2）。
另印 0.5 / 0.5 排名平均（DINOv3 + gbest8）。
用法：python dino3_gray.py [arch=vitb|vitl] [C=0.0003]
"""
import json, os, sys
import numpy as np
import torch, timm
import hotspot_cls as H
import gray_val as GV
import dino3_probe as D
from train_pdg import CACHE
from mix_scores import pct_rank
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
TAGS = ["sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1"]   # = gbest8 驗證版（orient_rescore.FOLD_TAGS）


def metr(yk, s, img):
    o = np.argsort(-s); prec = np.cumsum(yk[o]) / np.arange(1, len(o) + 1)
    ap = float((prec * yk[o]).sum() / yk.sum())
    return H.auc(yk, s), ap, GV.best_f1(yk, s)[0], GV.best_f1(yk, GV.capped(s, img, 1))[0], GV.best_f1(yk, GV.capped(s, img, 2))[0]


def main(arch="vitb", C=0.0003):
    torch.cuda.set_per_process_memory_fraction(0.3)
    cache = os.path.join(HERE, "runs", "dino3_feats_%s.npz" % arch)
    H.set_crop(64, 96); H.set_margin(0)
    X, y, ids = H.load_dataset()
    if os.path.exists(cache):
        z = np.load(cache); Fg, Fc = z["Fg"], z["Fc"]
    else:
        m = timm.create_model(D.NAMES[arch], pretrained=True, num_classes=0).cuda().eval()
        Fg, Fc = D.feats(m, arch, X), D.feats(m, arch, np.load(CACHE)["X_color"])
        np.savez(cache, Fg=Fg, Fc=Fc)
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    print("%-14s %-4s %6s %6s %7s %7s %7s" % ("設定", "fold", "AUC", "AP", "F1", "≤1", "≤2"))
    acc = {"gbest8": [], "dino3": [], "avg": []}
    for k in GV.FOLDS:
        mask = np.isin(ids, folds[k])
        if y[mask].sum() == 0:
            continue
        tr = ~mask
        sc = StandardScaler().fit(np.concatenate([Fg[tr], Fc[tr]]))
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(
            sc.transform(np.concatenate([Fg[tr], Fc[tr]])), np.concatenate([y[tr], y[tr]]))
        pd = clf.predict_proba(sc.transform(Fg[mask]))[:, 1]
        pg = GV.scores(TAGS, k, X, mask)
        for nm, s in (("gbest8", pg), ("dino3", pd), ("avg", 0.5 * (pct_rank(pg) + pct_rank(pd)))):
            r = metr(y[mask], s, ids[mask]); acc[nm].append(r)
            print("%-14s %-4s %6.4f %6.4f %7.3f %7.3f %7.3f" % ((nm,) + (k,) + r), flush=True)
    for nm, v in acc.items():
        v = np.array(v); print("%-14s 平均 %6.4f %6.4f %7.3f %7.3f %7.3f" % ((nm,) + tuple(v.mean(0))))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("arch", "vitb"), float(o.get("C", 0.0003)))
