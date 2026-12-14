# -*- coding: utf-8 -*-
"""12/3 主線：PU80 批（PU60_RM80 → PU80_RM80 新增 20 片，排行榜實測約 38% 真，低於刪片損益平衡約 41%）中，
仍在 base 選片、且不是方框面板的剩餘片改回 solar（最差的 10 片已由 GTPU80RM10 拿掉，剩下估約 36% 真）。base = OVCXRM10。
用法：python pu80_rest_rm_build.py
"""
import hashlib, json, os
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
B = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10.json"
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
d, keys, sel, by = color_base.load()
ch = lambda f: color_hot(L(f), d, sel, by)[0]
seg = ch(P + "PU80_RM80.json") - ch(P + "PU60_RM80.json")
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
S = L(B); cur, kj = color_hot(S, d, sel, by)
R = sorted(x for x in seg if x in cur and x not in M)
for x in R:
    kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
out = os.path.join(ROOT, B.replace(".json", "_PU80RM%d.json" % len(R))); assert not os.path.exists(out)
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("PU80 批 %d 片、仍選 %d、方框 %d → 刪 %d → %s（SHA-256 %s）" % (len(seg), sum(x in cur for x in seg), sum(x in M for x in seg), len(R), os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
