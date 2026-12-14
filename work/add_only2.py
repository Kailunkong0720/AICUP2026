# -*- coding: utf-8 -*-
"""只加不換（延伸版，11/26）：候選清單見 cand_list：前段 = add_only.py 的換進清單（逐位元相同），之後依保護公式分數往下延伸。
用法：python add_only2.py field=dt_dt_peak_scores.json k=80 base=<提交檔> out=<輸出> [pool=1400] [union=900（另加回主版本前 900 名不在選片的面板）]
"""
import collections, hashlib, json, os, sys
import numpy as np
import color_base, pdg3_build as P
from fs_eval import color_hot
from pdg_blend import rank01

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def cand_list(field, base, pool=1400, score=None, w=0.25, protect=790):
    """候選順序 = 保護公式（pdg3_build.select）的換進清單（依 g 排序，= add_only.py）
    + 之後依公式分數 s = (1−w)·rank(mix) + w·rank(g) 由高到低接下去（等於把公式選片數 900 往上加）。"""
    d, keys, sel, by = color_base.load()          # 11/27：不讀已知集（重現包）
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    pdg = np.array([d[k][j]["hot_pdg"] for k, j in keys])
    f = score if score is not None else np.array([json.load(open(os.path.join(HERE, field)))[k][str(j)] for k, j in keys])
    g = 0.5 * (rank01(pdg) + rank01(f))
    rep = P.select(d, sel, keys, pdg); nxt = P.select(d, sel, keys, g)
    gi = {x: v for x, v in zip(keys, rank01(g))}
    head = sorted((nxt - rep) - cur, key=lambda x: -gi[x])
    mix = np.array([sel[k][j]["mix"] for k, j in keys]); o = np.argsort(-mix, kind="stable")
    mr = np.empty(len(keys), int); mr[o] = np.arange(1, len(keys) + 1)
    conf = np.array([d[k][j]["conf"] for k, j in keys])
    s_ = (1 - w) * rank01(mix) + w * rank01(g)
    hs = set(head)
    tail = [keys[n] for n in np.argsort(-s_, kind="stable")
            if protect < mr[n] <= pool and conf[n] >= 0.65 and keys[n] not in cur and keys[n] not in rep and keys[n] not in hs and keys[n] in kj2obj]
    return head + tail, S, cur, kj2obj


def main(field, k, base, out, pool=1400, union=0):
    L, S, cur, kj2obj = cand_list(field, base, pool)
    if union:      # 11/27：另外把主版本 mix 前 union 名、但不在目前選片的面板也加回（被 palette-DG 公式換掉的邊界片）
        d, keys, sel, by = color_base.load()
        mix = np.array([sel[a][b]["mix"] for a, b in keys]); o = np.argsort(-mix, kind="stable")
        mr = np.empty(len(keys), int); mr[o] = np.arange(1, len(keys) + 1)
        extra = [keys[n] for n in range(len(keys)) if mr[n] <= union and keys[n] not in cur and keys[n] in kj2obj and keys[n] not in set(L[:k])]
        L = L[:k] + extra; k = len(L)
    reasons = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj2obj[x]])
    reason = reasons.most_common(1)[0][0]
    for x in L[:k]:
        kk, i = kj2obj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    json.dump(S, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("候選 %d、新增 %d → %s（SHA-256 %s）" % (len(L), min(k, len(L)), out, hashlib.sha256(open(os.path.join(ROOT, out), "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["field"], int(o["k"]), o["base"], o["out"], int(o.get("pool", 1400)), int(o.get("union", 0)))
