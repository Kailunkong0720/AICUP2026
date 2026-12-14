# -*- coding: utf-8 -*-
"""12/4 主線：多版 DLLP-CNN 共識 + 已測批次排除，在目前最佳檔上加 / 刪（全自動、可重現；分數檔皆存檔）。
分數來源（同一 keys 順序）：v1 全批次 dllp_cnn_scores.json、v1 留出 dllp_cnn_val.npy、v2 dllp_cnn2_scores.json（含 12/4 段 A/B）、
  v3 上下文 dllp_cnn3_scores.json。加片依 min(各版) 由高到低、刪片依 max(各版) 由低到高。
排除（12/4 段 A 教訓：30 片裡 9 片是舊批次實測「多半假」的面板，CNN 又排上來 → 約 15% 真）：
  加片不碰：今日已測加片組（ADD10 / 段 A / 段 B）、任一「刪片批真比例 ≤ .25」或「加片批 ≤ .15」的成員
  刪片不碰：方框面板、任一「加片批 ≥ .85」或「刪片批 ≥ .6」的成員
用法：python cnn_ens_build.py base=<檔> add=15 rm=15 [tag=ENS] [dry=0]
"""
import collections, hashlib, json, os, sys
import numpy as np
import color_base, dllp_cnn as DC
import sq_cnn_add as A
from fs_eval import color_hot
from dllp import ALL
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
B = DC.MH
R1120 = B + "_CNNADD10_CNNRM10_SEGB_R1120.json"


def main(base=R1120, add=15, rm=15, tag="ENS", dry=False):
    d, keys, sel, by = color_base.load(); cache = {}
    ch = lambda f: cache.setdefault(f, color_hot(json.load(open(os.path.join(ROOT, f), encoding="utf-8")), d, sel, by)[0])
    def sm(f):
        S = json.load(open(os.path.join(HERE, f))); return np.array([S[k][str(j)] for k, j in keys])
    srcs = [sm("dllp_cnn_scores.json"), np.load(os.path.join(HERE, "dllp_cnn_val.npy")), sm("dllp_cnn2_scores.json"), sm("dllp_cnn3_scores.json")]
    P = np.vstack(srcs); lo, hi = P.max(0), P.min(0); idx = {x: n for n, x in enumerate(keys)}
    bad, good = set(), set()
    for nm, a, b, kind, v in ALL + DC.NEW3:
        if not (os.path.exists(os.path.join(ROOT, a)) and os.path.exists(os.path.join(ROOT, b))): continue
        S = ch(b) - ch(a) if kind == "add" else ch(a) - ch(b)
        p = DC.rate(kind, len(S), v) if any(nm == t[0] for t in DC.NEW3) else v
        if (kind == "rm" and p <= 0.25) or (kind == "add" and p <= 0.15): bad |= S
        if (kind == "add" and p >= 0.85) or (kind == "rm" and p >= 0.6): good |= S
    h0, h10, h40, h60 = [ch(B + s) for s in (".json", "_CNNADD10_CNNRM10.json", "_CNNADD40_CNNRM20.json", "_CNNADD60_CNNRM30.json")]
    tested_add = (h10 - h0) | (h40 - h10) | (h60 - h40)
    M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
    S0 = json.load(open(os.path.join(ROOT, base), encoding="utf-8")); cur, kj = color_hot(S0, d, sel, by)
    reason = collections.Counter(S0[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]
    U = sorted([x for x in keys if x not in cur and x in kj and d[x[0]][x[1]]["conf"] >= 0.65 and x not in tested_add and x not in bad], key=lambda x: -hi[idx[x]])
    R = sorted([x for x in cur if x in kj and x not in M and x not in good], key=lambda x: lo[idx[x]])
    XA, XR = U[:add], R[:rm]
    print("排除：已證實偏假 %d、偏真 %d；加片候選 %d、刪片候選 %d" % (len(bad), len(good), len(U), len(R)))
    if XA: print("加 %d：共識 min %.3f–%.3f（平均 %.3f）；各版平均 %s" % (len(XA), hi[idx[XA[0]]], hi[idx[XA[-1]]], np.mean([hi[idx[x]] for x in XA]), [round(float(P[m][[idx[x] for x in XA]].mean()), 3) for m in range(4)]))
    if XR: print("刪 %d：共識 max %.3f–%.3f（平均 %.3f）；各版平均 %s" % (len(XR), lo[idx[XR[0]]], lo[idx[XR[-1]]], np.mean([lo[idx[x]] for x in XR]), [round(float(P[m][[idx[x] for x in XR]].mean()), 3) for m in range(4)]))
    for nmx, Xs in (("加", U[:40]), ("刪", R[:40])):
        print("  %s 候選每 10 片共識：%s" % (nmx, [round(float(np.mean([(hi if nmx == "加" else lo)[idx[x]] for x in Xs[a:a + 10]])), 3) for a in range(0, 40, 10)]))
    if dry: return
    S = json.loads(json.dumps(S0))
    for x in XA:
        kk, i = kj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    for x in XR:
        kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
    out = os.path.join(ROOT, base.replace(".json", "_%sA%dR%d.json" % (tag, add, rm))); assert not os.path.exists(out), out
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", R1120), int(o.get("add", 15)), int(o.get("rm", 15)), o.get("tag", "ENS"), o.get("dry", "0") == "1")
