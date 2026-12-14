# -*- coding: utf-8 -*-
"""12/02 主線的 BLOB20 測試檔（原本在終端機臨時產生，12/10 由當時的指令原樣整理成腳本，供第 60 步的批次比對重建用）。全自動。
方框 CNN 第 2 輪的低信心命中（.5 ≤ p < .999），排除已過濾方框 6 px 內與中心 4 px 暗縫 → 未選、偵測信心 ≥ .65、
不在已測批次的彩色面板依 p 取前 20 → 改 hotspot。用法：python blob20_build.py [outdir=<資料夾，預設專案根目錄>]
"""
import collections, hashlib, json, os, sys
import numpy as np, cv2
import color_base
from fs_eval import color_hot
import sq_cnn_add as A

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
o = dict(a.split("=", 1) for a in sys.argv[1:])
d, keys, sel, by = color_base.load()
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8")); ch = lambda f: color_hot(L(f), d, sel, by)[0]
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
FIN = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10.json"
S = L(FIN); cur, kj = color_hot(S, d, sel, by)
R = json.load(open(os.path.join(HERE, "sq_cnn_hits_r2.json"))); F = json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json")))
yy, xx = np.mgrid[-4:5, -4:5]; disk = (yy ** 2 + xx ** 2) <= 16; low = {}
for k, hs in R.items():
    im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
    gp = cv2.copyMakeBorder(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), 8, 8, 8, 8, cv2.BORDER_CONSTANT)
    low[k] = [[cx, cy, p] for cx, cy, p in hs if 0.5 <= p < 0.999 and all(abs(cx - a[0]) > 6 or abs(cy - a[1]) > 6 for a in F.get(k, []))
              and not (gp[cy + 4:cy + 13, cx + 4:cx + 13][disk] < 50).any()]
Pl = A.panels(low, sel, by)
tested = set()
for f, base in [(P + "PU80_RM80_SUPADD90_LLPADD20.json", P + "PU80_RM80_SUPADD90.json"), (P + "PU80_RM80_SUPADD120.json", P + "PU80_RM80_SUPADD90.json"),
                (P + "F3OUT20.json", P[:-1] + ".json"), ("submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_V2P20.json", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json"),
                (P + "PU40_HN9.json", P + "PU40.json")]:
    tested |= ch(f) - ch(base)
U = sorted([x for x in Pl if x not in cur and x in kj and d[x[0]][x[1]]["conf"] >= 0.65 and x not in tested], key=lambda x: -Pl[x])
add = U[:20]
reason = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]
for x in add:
    kk, i = kj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
out = os.path.join(o.get("outdir", ROOT), FIN.replace(".json", "_BLOB20.json")); assert not os.path.exists(out), "檔名已存在"
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("候選 %d、加 %d（p %.3f–%.3f）→ %s（SHA-256 %s）" % (len(U), len(add), Pl[add[-1]], Pl[add[0]], os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
