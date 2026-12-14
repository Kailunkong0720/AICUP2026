# -*- coding: utf-8 -*-
"""比較重新訓練的 DLLP-CNN 分數與比賽時存檔的分數，並量測對最終提交檔的影響（12/10）。
用法（work/ 下）：
  python dllp_retrain_compare.py scores old=<存檔分數資料夾> new=<重訓分數資料夾>
      兩個資料夾各含 dllp_cnn_val.npy、dllp_cnn_scores.json、dllp_cnn2_scores.json、dllp_cnn3_scores.json（缺的略過）。
      輸出全部面板的等級相關、平均絕對差，以及 MH110 上各選片段的重疊片數。
  python dllp_retrain_compare.py final old=<提交檔> new=<提交檔>
      兩個提交檔外框與順序相同，輸出類別不同的物件數。"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); o = dict(a.split("=", 1) for a in sys.argv[2:])
if sys.argv[1] == "final":
    A, B = (json.load(open(o[k], encoding="utf-8")) for k in ("old", "new")); n = {}; assert list(A) == list(B)
    for f in A:
        assert len(A[f]) == len(B[f]), f
        for u, v in zip(A[f], B[f]):
            assert u["points"] == v["points"], f
            if u["label"] != v["label"]: t = u["label"] + " → " + v["label"]; n[t] = n.get(t, 0) + 1
    print("類別不同：", n, "合計", sum(n.values())); sys.exit()
import color_base, dllp_cnn as DC
from fs_eval import color_hot
d, keys, sel, by = color_base.load()
hot = color_hot(json.load(open(os.path.join(ROOT, DC.MH + ".json"), encoding="utf-8")), d, sel, by)[0]; H = np.array([x in hot for x in keys]); res = {}
for f in ("dllp_cnn_val.npy", "dllp_cnn_scores.json", "dllp_cnn2_scores.json", "dllp_cnn3_scores.json"):
    p, q = os.path.join(o["old"], f), os.path.join(o["new"], f)
    if not (os.path.exists(p) and os.path.exists(q)): continue
    if f.endswith(".npy"): a, b = (np.load(z).astype(float).ravel() for z in (p, q))
    else: a, b = (np.array([S[k][str(j)] for k, j in keys]) for S in (json.load(open(z)) for z in (p, q)))
    r = {"spearman": round(float(spearmanr(a, b)[0]), 4), "mean_abs_diff": round(float(np.abs(a - b).mean()), 4), "max_abs_diff": round(float(np.abs(a - b).max()), 4)}
    for nm, m, sg, ks in (("add", ~H, -1, (10, 40, 60)), ("remove", H, 1, (10, 20, 30))):
        i = np.where(m)[0]; pa, pb = i[np.argsort(sg * a[i], kind="stable")], i[np.argsort(sg * b[i], kind="stable")]
        for k in ks: r["%s_top%d" % (nm, k)] = int(len(set(pa[:k].tolist()) & set(pb[:k].tolist())))
    res[f] = r; print(f, r)
json.dump(res, open(os.path.join(HERE, "dllp_retrain_compare.json"), "w"), indent=1)
