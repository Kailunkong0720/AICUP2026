# -*- coding: utf-8 -*-
"""12/1 晚 主線：PU 方框正例模型分數最低的「無方框彩色選片」改回 solar_panel（外框不動、拿掉理由）。全自動、不讀排行榜已知集（已知集只用來評估）。
損益平衡：拿掉一片真熱點 ≈ −(2v−F)/N、拿掉一片假熱點 ≈ +F/N → 真比例 < 約 37% 才划算。
用法：python pu_remove_build.py base=<提交檔> out=<輸出> k=50
"""
import hashlib, json, os, sys
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
o = dict(a.split("=", 1) for a in sys.argv[1:])
d, keys, sel, by = color_base.load()
PU = json.load(open(os.path.join(HERE, o.get("scores", "pu_marker_scores.json"))))   # scores= / p2=（12/1 fork 重現用，預設不變）
P2 = set(A.panels(json.load(open(os.path.join(HERE, o.get("p2", "sq_cnn_hits_r2_f.json")))), sel, by))
S = json.load(open(os.path.join(ROOT, o["base"]), encoding="utf-8"))
cur, kj = color_hot(S, d, sel, by)
L = sorted([x for x in cur if x not in P2], key=lambda x: PU[x[0]][str(x[1])])[:int(o["k"])]
for x in L:
    kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
out = os.path.join(ROOT, o["out"]); assert not os.path.exists(out), "檔名已存在"
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("改回 solar %d（PU %.5f–%.5f）→ %s（SHA-256 %s）" % (len(L), PU[L[0][0]][str(L[0][1])], PU[L[-1][0]][str(L[-1][1])], o["out"], hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
