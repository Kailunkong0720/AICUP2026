# -*- coding: utf-8 -*-
"""12/3 主線：刪除排行榜實測低於損益平衡的批次 —— CX 第 21–40 片（11/28：CX20 → CX40 的 Δhotspot −0.00044，約 29–30% 真）。
現在 hotspot F ≈ .73：拿掉一片真 ≈ −0.0005、拿掉一片假 ≈ +0.00035 → 損益平衡真比例約 41%；30% 真 → 每片期望 +0.00009。
只刪仍在 base 選片、且不是方框面板（sq_cnn_hits_r2_f）的那幾片；外框不動。base = OVFIX。
用法：python cx2140_rm_build.py
"""
import sys, hashlib, json, os
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20"
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
d, keys, sel, by = color_base.load()
ch = lambda f: color_hot(L(f), d, sel, by)[0]
seg = ch("submission_AUTO_OBBT_EOP_FF26LIS_A80_CX40.json") - ch("submission_AUTO_OBBT_EOP_FF26LIS_A80_CX20.json")
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
O = dict(a.split("=", 1) for a in sys.argv[1:])            # base= / out=（12/3 fork 重現用；預設不變）
S = L(O.get("base", P + "_OVFIX.json")); cur, kj = color_hot(S, d, sel, by)
R = sorted(x for x in seg if x in cur and x not in M)
for x in R:
    kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
out = os.path.join(ROOT, O.get("out", P + "_OVCXRM%d.json" % len(R))); assert not os.path.exists(out)
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("CX21–40 段 %d 片；仍選 %d；方框 %d；刪 %d → %s（SHA-256 %s）" % (len(seg), sum(x in cur for x in seg), sum(x in M for x in seg), len(R), os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
