# -*- coding: utf-8 -*-
"""12/4 主線：兩個「接近損益平衡」的已測集合，用已驗證的第 1 版 DLLP-CNN（12/3 留出 .745）切半，只把較像 hotspot 的一半加回（全自動、可重現）。
  ENSA20（第 4 測，共識加 20，實測約 32% 真）→ v1（fit + val 平均）最高 10 片加入
  ENS 刪 30（第 3 測，約 40% 真）→ 被刪的 30 片中 v1 最高 10 片加回
base = …_SEGB_R1120_ENSA0R30.json（0.9287899）；輸出 base_RA20.json
用法：python cnn_readd_build.py [k1=10] [k2=10]
"""
import collections, hashlib, json, os, sys
import numpy as np
import color_base, dllp_cnn as DC
from fs_eval import color_hot
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
B = DC.MH
R1120 = B + "_CNNADD10_CNNRM10_SEGB_R1120.json"; BEST = R1120.replace(".json", "_ENSA0R30.json"); T4 = BEST.replace(".json", "_ENSA20R0.json")


def main(k1=10, k2=10, base=None, t4=None, r1120=None, out=None):
    # base= / t4= / r1120= / out=（12/9 fork 重現用；預設 = 原本寫死的根目錄檔名，行為不變）
    base, t4, r1120 = base or BEST, t4 or T4, r1120 or R1120
    d, keys, sel, by = color_base.load(); idx = {x: n for n, x in enumerate(keys)}
    S1 = json.load(open(os.path.join(HERE, "dllp_cnn_scores.json"))); V = np.load(os.path.join(HERE, "dllp_cnn_val.npy"))
    v1 = lambda x: (S1[x[0]][str(x[1])] + V[idx[x]]) / 2
    L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
    S0 = L(base); cur, kj = color_hot(S0, d, sel, by); h4 = color_hot(L(t4), d, sel, by)[0]; hR = color_hot(L(r1120), d, sel, by)[0]
    reason = collections.Counter(S0[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]
    A1 = sorted(h4 - cur, key=lambda x: -v1(x)); A2 = sorted(hR - cur, key=lambda x: -v1(x))
    X = A1[:k1] + A2[:k2]
    print("ENSA20 %d 片 v1 前 %d：%.3f vs 其餘 %.3f；ENS 刪 %d 片 v1 前 %d：%.3f vs 其餘 %.3f" % (len(A1), k1, np.mean([v1(x) for x in A1[:k1]]), np.mean([v1(x) for x in A1[k1:]]),
          len(A2), k2, np.mean([v1(x) for x in A2[:k2]]), np.mean([v1(x) for x in A2[k2:]])))
    S = json.loads(json.dumps(S0))
    for x in X:
        kk, i = kj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    out = os.path.join(ROOT, out or BEST.replace(".json", "_RA%d.json" % (k1 + k2))); assert not os.path.exists(out), out
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("k1", 10)), int(o.get("k2", 10)), o.get("base"), o.get("t4"), o.get("r1120"), o.get("out"))
