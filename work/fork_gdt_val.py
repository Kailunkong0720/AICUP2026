# -*- coding: utf-8 -*-
"""fork（11/27 晚）：灰階近拍 GDT（0.75 gbest8 + 0.25 dt）換成更好的 dt 變體，三場地留一驗證（只用 CPU）。
dt 變體來自 fork_dt_grid_train.npz（峰值百分位 × 刻度網格，fork_dt_variants 系列）；gbest8 = 各 fold OOF 模型（同 dt_gray_val.py）。
指標同 gray_val：最佳 F1（全域）、每圖 ≤1、≤2；fold 1 近拍不可變差。
用法：CUDA_VISIBLE_DEVICES= python fork_gdt_val.py
"""
import json, os
import numpy as np
import hotspot_cls as H, gray_val as GV
from mix_scores import pct_rank
from fork_dt_variants import metr
HERE = os.path.dirname(os.path.abspath(__file__))
TAGS = ["sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1"]
H.set_crop(64, 96); H.set_margin(0)
X, y, ids = H.load_dataset()
z = np.load(os.path.join(HERE, "fork_dt_grid_train.npz"))
assert np.array_equal(z["ids"], ids)
P, IMG, Q = z["P"], z["IMG"], list(z["Q"])
gn, g0, g99, g995, g999 = IMG.T
qi = {q: i for i, q in enumerate(Q)}
V = {"dt_peak(現行)": (P[:, qi[98]] - gn) / np.maximum(gn - g0, 5),
     "p998/Gn-G0": (P[:, qi[99.8]] - gn) / np.maximum(gn - g0, 5),
     "p995/range": (P[:, qi[99.5]] - gn) / np.maximum(g995 - g0, 5),
     "p998/range": (P[:, qi[99.8]] - gn) / np.maximum(g995 - g0, 5),
     "max/range": (P[:, qi[100.0]] - gn) / np.maximum(g995 - g0, 5)}
V = {k: np.nan_to_num(v, nan=-9) for k, v in V.items()}
folds = json.load(open(os.path.join(HERE, "folds.json")))
res = {}
for k in GV.FOLDS:
    mask = np.isin(ids, folds[k])
    if y[mask].sum() == 0:
        continue
    pg = GV.scores(TAGS, k, X, mask)
    res.setdefault("gbest8", []).append(metr(y[mask], pg, ids[mask]))
    for nm, v in V.items():
        for w in (0.25, 0.5):
            s = (1 - w) * pct_rank(pg) + w * pct_rank(v[mask])
            res.setdefault("%s w%.2f" % (nm, w), []).append(metr(y[mask], s, ids[mask]))
print("%-22s %s" % ("設定", "   ".join("fold%s AUC/AP/F1/≤1" % k for k in GV.FOLDS)))
for nm, v in res.items():
    print("%-22s %s" % (nm, "   ".join("%.3f/%.3f/%.3f/%.3f" % tuple(r) for r in v)))
