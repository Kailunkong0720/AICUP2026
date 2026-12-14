# -*- coding: utf-8 -*-
"""彩色 hotspot 新分數的篩選與候選檔（11/25）。
篩選：排行榜反推的已知真 / 已知假（screen._load 的 lf/lt + fs_eval.CODEX 三組）只拿來「評估」新分數（AUC、換片中已知真 / 假的數量），
不拿來挑個別面板。候選：在目前最終檔的彩色 hotspot（900 片）上，用「目前混合分數 + w × 新分數百分位」重新排名，
只在名次邊界交換（換出 = 目前選片中新排名最低的 m 片，換進 = 非選片中新排名最高的 m 片，m = 新排名前 900 和目前選片的差），
理由用彩色 hotspot 共用的那句。
用法：python syn_eval.py field=syn_hot_scores.json [w=1.5] [out=submission_...json]
"""
import json, os, sys, collections, hashlib
import numpy as np
import screen
from fs_eval import color_hot, CODEX
from hotspot_cls import auc
from color_view_nms import FIELDS, WEIGHTS, pct_rank

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
L = lambda p: json.load(open(os.path.join(ROOT, p), encoding="utf-8"))


def known():
    C = screen._load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    by = {}
    for k, j in keys:
        by.setdefault(k, []).append(j)
    prev, _ = color_hot(L("FINAL_submission_fg_strip_or_dense_trk.json"), d, sel, by)
    sets = {"lf/lt": (C["lf"], C["lt"])}
    for name, path in CODEX.items():
        X, _ = color_hot(json.load(open(path, encoding="utf-8")), d, sel, by)
        sets[name] = (X - prev, prev - X)
    KF = set().union(*[f for f, _ in sets.values()]); KT = set().union(*[t for _, t in sets.values()])
    return C, d, keys, sel, by, KT, KF


def main(field, w=1.5, out=None, base="FINAL_submission_AUTO_OBBT_EOP.json"):
    C, d, keys, sel, by, KT, KF = known()
    new = json.load(open(os.path.join(HERE, field), encoding="utf-8"))
    sc = np.array([new[k][str(j)] for k, j in keys])
    R = np.zeros(len(keys))
    for f, ww in zip(FIELDS, WEIGHTS):
        R += ww * pct_rank(np.array([d[k][j][f] for k, j in keys], float))
    lab = np.array([1 if x in KT else (0 if x in KF else -1) for x in keys])
    m = lab >= 0
    print("已知真 %d / 已知假 %d" % ((lab == 1).sum(), (lab == 0).sum()))
    for nm, v in [("新分數", sc), ("an_knn", np.array([d[k][j]["an_knn"] for k, j in keys])),
                  ("hot_cc", np.array([d[k][j]["hot_cc"] for k, j in keys])), ("目前混合", R)]:
        print("  %-8s 已知真 vs 已知假 AUC %.3f" % (nm, auc(lab[m], v[m])))
    S = L(base)
    cur, kj2obj = color_hot(S, d, sel, by)
    print("目前彩色選片 %d（對到分數檔 %d）" % (sum(o["label"] == "hotspot" for k in S if k in by for o in S[k]), len(cur)))
    for ww in ([w] if out else [0.5, 1.0, 1.5, 3.0, 6.0, -1]):
        M = pct_rank(sc) if ww < 0 else R + ww * pct_rank(sc)      # w < 0：完全取代目前混合分數
        rank = {x: v for x, v in zip(keys, M)}
        cand = [x for x in keys if x in kj2obj]
        top = set(sorted(cand, key=lambda x: -rank[x])[:len(cur)])
        out_, in_ = cur - top, top - cur
        print("  w=%.1f 換 %3d｜換出∩已知真 %3d、∩已知假 %2d｜換進∩已知假 %3d、∩已知真 %2d｜估 Δ≈ %+.1f TP" % (
            ww, len(out_), len(out_ & KT), len(out_ & KF), len(in_ & KF), len(in_ & KT),
            0.45 * len(in_ & KT) + 0.1 * len(in_ & KF) - 0.45 * len(out_ & KT) - 0.1 * len(out_ & KF)))
    if out:
        reasons = collections.Counter(S[k][i].get("reason") for x in cur for k, i in [kj2obj[x]])
        reason = reasons.most_common(1)[0][0]
        for x in out_:
            k, i = kj2obj[x]; S[k][i] = {"label": "solar_panel", "points": S[k][i]["points"]}
        for x in in_:
            k, i = kj2obj[x]; S[k][i] = {"label": "hotspot", "points": S[k][i]["points"], "reason": reason}
        path = os.path.join(ROOT, out)
        json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
        print("→ %s 換出 %d、換進 %d（SHA-256 %s）" % (out, len(out_), len(in_), hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["field"], float(o.get("w", 1.5)), o.get("out"))
