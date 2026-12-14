# -*- coding: utf-8 -*-
"""12/2 主線：分組測試刪片（GTPU80RM10）。PU80 批（PU60_RM80 → PU80_RM80 新增的彩色 hotspot）中仍在 base 選片者，依主版本 mix 由低到高取前 k 改回 solar。
用法：python gt_remove_build.py base=<提交檔> out=<輸出> [k=10]
"""
import hashlib, json, os, sys
import color_base
from fs_eval import color_hot
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
o = dict(a.split("=", 1) for a in sys.argv[1:])
d, keys, sel, by = color_base.load()
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8")); ch = lambda f: color_hot(L(f), d, sel, by)[0]
pu80 = ch(P + "PU80_RM80.json") - ch(P + "PU60_RM80.json")
S = L(o["base"]); cur, kj = color_hot(S, d, sel, by)
R = sorted([x for x in pu80 if x in cur], key=lambda x: sel[x[0]][x[1]]["mix"])[:int(o.get("k", 10))]
for x in R:
    kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
out = os.path.join(ROOT, o["out"]); assert not os.path.exists(out), "檔名已存在"
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("改回 solar %d → %s（SHA-256 %s）" % (len(R), o["out"], hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
