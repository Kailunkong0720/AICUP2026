# -*- coding: utf-8 -*-
"""12/3 主線：刪除排行榜實測低於損益平衡的 dt 加片段（11/26 只加曲線：HDTA 第 1–10 片約 29% 真、第 21–30 片約 37% 真；
損益平衡約 41%）。只刪仍在 base 選片、且不是方框面板的；外框不動。base = OVCXRM10（CX21–40 刪除，已證實 +0.00024）。
用法：python hdta_seg_rm_build.py [base=] [out=] [segs=1,3|3|1]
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
H = "submission_AUTO_OBBT_EOP_FF26LI_HDTA%d.json"
s1 = ch(H % 10) - ch("FINAL_submission_AUTO_OBBT_EOP_FF26LI.json")
s3 = ch(H % 30) - ch(H % 20)
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
O = dict(a.split("=", 1) for a in sys.argv[1:])            # base= / out=（12/3 fork 重現用；預設不變）
S = L(O.get("base", P + "_OVCXRM10.json")); cur, kj = color_hot(S, d, sel, by)
SEG = {"1": s1, "3": s3}                                  # segs=1,3（預設兩段 = HDRM10）；segs=3 只刪第 21–30 段（12/3 Codex 拆段驗證 +0.00007）
U = set().union(*[SEG[t] for t in O.get("segs", "1,3").split(",")])
R = sorted(x for x in U if x in cur and x not in M)
for x in R:
    kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
out = os.path.join(ROOT, O.get("out", P + "_OVCXRM10_HDRM%d.json" % len(R))); assert not os.path.exists(out)
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("HDTA 1–10：%d 片（仍選 %d、方框 %d）；21–30：%d 片（仍選 %d、方框 %d）；刪 %d → %s（SHA-256 %s）" % (
    len(s1), sum(x in cur for x in s1), sum(x in M for x in s1), len(s3), sum(x in cur for x in s3), sum(x in M for x in s3), len(R), os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
