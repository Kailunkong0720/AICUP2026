# -*- coding: utf-8 -*-
"""彩色 hotspot 判斷者的無標籤集成權重：Spectral Meta-Learner（Parisi et al., PNAS 2014）（11/25）。
假設各判斷者在給定真實類別下條件獨立 → 判斷者分數（百分位）的共變異矩陣非對角部分是秩一 λ v vᵀ，
v_i 和判斷者 i 的平衡正確率 − 0.5 成正比 → 用 v 當權重（取代排行榜調出的手動權重）。
同一家族的判斷者誤差相關（違反假設）→ 每個家族先取平均成一票。
用法：python sml_mix.py → work/sml_scores.json（同 syn_hot_scores.json 格式）
"""
import json, os
import numpy as np
from color_view_nms import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))
FAM = {"knn": ["an_knn"], "resid": ["an_resid"], "cls": ["hot_cc"], "cons": ["hot_consq"], "pdg": ["hot_pdg"],
       "qwen4": ["vlm_avg"], "qwen8": ["vlm8_avg"], "ivl8": ["vlmI_avg3"], "ivl14": ["vlmJ_avg3"], "q27": ["q38_avg3"],
       "gemma": ["g4_f"], "glm": ["glm_avg"], "mimo": ["mimo_avg"], "dino": ["an_dino"], "rpca": ["an_rpca"]}


def rank1(Q, it=200):
    """只用非對角元素估 Q ≈ v vᵀ（交替最小平方）。"""
    m = len(Q); v = np.sqrt(np.abs(np.diag(Q)))
    for _ in range(it):
        for i in range(m):
            o = [j for j in range(m) if j != i]
            v[i] = np.dot(Q[i, o], v[o]) / max(np.dot(v[o], v[o]), 1e-12)
    return v


def main():
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    keys = [(k, j) for k in sorted(d) for j, o in enumerate(d[k]) if o.get("color")]
    names = list(FAM)
    X = np.stack([np.mean([pct_rank(np.array([d[k][j][f] for k, j in keys], float)) for f in FAM[n]], 0) for n in names])
    Q = np.cov(X)
    v = rank1(Q)
    if v.sum() < 0:
        v = -v
    print("家族權重（v，越大越可靠）：")
    for n, x in sorted(zip(names, v), key=lambda t: -t[1]):
        print("  %-6s %+.4f" % (n, x))
    w = np.clip(v, 0, None)
    sc = (w[:, None] * X).sum(0) / w.sum()
    res = {}
    for (k, j), x in zip(keys, sc):
        res.setdefault(k, {})[str(j)] = round(float(x), 5)
    json.dump(res, open(os.path.join(HERE, "sml_scores.json"), "w", encoding="utf-8"))
    print("→ sml_scores.json")


if __name__ == "__main__":
    main()
