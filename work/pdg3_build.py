# -*- coding: utf-8 -*-
"""彩色 hotspot 候選（11/25 晚）：用「目前最終檔的選片公式」換掉 / 加上新的 palette-DG 判斷者（DINOv3 版）。
目前最終檔的彩色選片 = Codex protected790：s = 0.75 × rank(主版本 mix) + 0.25 × rank(hot_pdg)，
主版本 mix 前 790 名固定保留、只有前 1,400 名可換進、偵測信心 < 0.65 的面板維持主版本標籤，取前 900。
這裡先用 hot_pdg 重現目前選片（檢查公式），再把 hot_pdg 換成：
  mode=replace：新分數（例如 DINOv3 palette-DG 的 3 seed 平均）
  mode=avg：rank(hot_pdg) 與 rank(新分數) 平均（降低 seed 變異，palette-DG 6 seed 曾因 seed 差異掉分）
只改彩色 hotspot 標籤（外框不動），換片套到 base（預設 FINAL_submission_AUTO_OBBT_EOP.json），理由用彩色 hotspot 共用那句。
已知集（排行榜反推）只用來印出評估，不參與選片。
用法：python pdg3_build.py field=pdg3_cnb_scores.json [mode=avg] [out=submission_...json] [base=...] [k=只取前 k 對]
"""
import collections, hashlib, json, os, sys
import numpy as np
from pdg_blend import rank01
import syn_eval as SE
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def select(d, sel, keys, f, w=0.25, protect=790, pool=1400, n=900):
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    s = (1 - w) * rank01(mix) + w * rank01(f)
    low = np.array([d[k][j]["conf"] < 0.65 for k, j in keys])
    was = np.array([sel[k][j].get("hot") == 1.0 for k, j in keys])
    s = np.where(low, np.where(was, 2.0, -1.0), s)
    order = np.argsort(-mix, kind="stable")
    mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    s = np.where((mrank <= protect) & ~low, 3.0, s)
    s = np.where((mrank > pool) & ~(low & was), -1.0, s)
    return {keys[i] for i in np.argsort(-s, kind="stable")[:n]}


def main(field, mode="avg", out=None, base="FINAL_submission_AUTO_OBBT_EOP.json", k=None):
    C, d, keys, sel, by, KT, KF = SE.known()
    pdg = np.array([d[k][j]["hot_pdg"] for k, j in keys])
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    rep = select(d, sel, keys, pdg)
    print("重現檢查：公式選片 %d、最終檔彩色 hotspot %d、差 %d / %d" % (len(rep), len(cur), len(rep - cur), len(cur - rep)))
    new = json.load(open(os.path.join(HERE, field), encoding="utf-8"))
    f = np.array([new[k][str(j)] for k, j in keys])
    print("新分數和 hot_pdg 的等級相關 %.3f" % np.corrcoef(rank01(f), rank01(pdg))[0, 1])
    g = f if mode == "replace" else 0.5 * (rank01(pdg) + rank01(f))
    nxt = select(d, sel, keys, g)
    # 換片 = 「新公式 vs 重現公式」的差（只歸因於新判斷者），套到最終檔：換出須在最終檔選片中、換進須不在；兩邊取同數量
    gi = {x: v for x, v in zip(keys, rank01(g))}
    o_ = sorted((rep - nxt) & cur, key=lambda x: gi[x]); i_ = sorted((nxt - rep) - cur, key=lambda x: -gi[x])
    m = min(len(o_), len(i_))
    if k is not None:              # 11/26：只取最有把握的前 k 對（換進 = 新分數最高、換出 = 新分數最低）
        m = min(m, int(k))
    o_, i_ = set(o_[:m]), set(i_[:m])
    print("%s：換 %d｜換出∩已知真 %d、∩已知假 %d｜換進∩已知假 %d、∩已知真 %d｜估 Δ≈ %+.1f TP" % (
        mode, len(o_), len(o_ & KT), len(o_ & KF), len(i_ & KF), len(i_ & KT),
        0.45 * len(i_ & KT) + 0.1 * len(i_ & KF) - 0.45 * len(o_ & KT) - 0.1 * len(o_ & KF)))
    if out:
        reasons = collections.Counter(S[k][i].get("reason") for x in cur for k, i in [kj2obj[x]])
        reason = reasons.most_common(1)[0][0]
        for x in o_:
            k, i = kj2obj[x]; S[k][i] = {"label": "solar_panel", "points": S[k][i]["points"]}
        for x in i_:
            k, i = kj2obj[x]; S[k][i] = {"label": "hotspot", "points": S[k][i]["points"], "reason": reason}
        path = os.path.join(ROOT, out)
        json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
        print("→ %s 換出 %d、換進 %d（SHA-256 %s）" % (out, len(o_), len(i_), hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["field"], o.get("mode", "avg"), o.get("out"), o.get("base", "FINAL_submission_AUTO_OBBT_EOP.json"), o.get("k"))
