# -*- coding: utf-8 -*-
"""12/2 主線：刪片候選。
mode=llp：已選、無方框、sup_llp 分數 ≤ thr 的彩色 hotspot 改回 solar（= LLPRM15，thr .30）
mode=ens：已選、無方框、非原始選片（不在 FF26LIS 彩色 hotspot）依 sup_llp / sup_color5 / pu_marker 三者百分位和由低到高取前 k 改回 solar
用法：python llp_remove_build.py base=<提交檔> out=<輸出> mode=llp thr=0.30 ｜ mode=ens k=10
"""
import hashlib, json, os, sys
import numpy as np
import color_base
from fs_eval import color_hot
from mix_scores import pct_rank
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
o = dict(a.split("=", 1) for a in sys.argv[1:])
d, keys, sel, by = color_base.load()
LL = json.load(open(os.path.join(HERE, "sup_llp_scores.json")))
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
S = json.load(open(os.path.join(ROOT, o["base"]), encoding="utf-8")); cur, kj = color_hot(S, d, sel, by)
if o.get("mode", "llp") == "llp":
    R = [x for x in cur if x not in M and LL[x[0]][str(x[1])] <= float(o.get("thr", 0.30))]
else:
    ff = color_hot(json.load(open(os.path.join(ROOT, "submission_AUTO_OBBT_EOP_FF26LIS.json"), encoding="utf-8")), d, sel, by)[0]
    F = [LL, json.load(open(os.path.join(HERE, "sup_color5_scores.json"))), json.load(open(os.path.join(HERE, "pu_marker_scores.json")))]
    C = sorted(x for x in cur if x not in M and x not in ff)
    r = sum(pct_rank(np.array([f[k][str(j)] for k, j in C])) for f in F)
    R = [C[n] for n in np.argsort(r, kind="stable")[:int(o.get("k", 10))]]
for x in R:
    kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
out = os.path.join(ROOT, o["out"]); assert not os.path.exists(out), "檔名已存在"
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("改回 solar %d → %s（SHA-256 %s）" % (len(R), o["out"], hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
