# -*- coding: utf-8 -*-
"""conan-gpu 12/01：比賽技巧離線驗證 ③「標籤偏移（各場地 hotspot 比例不同）EM 校正」—— Saerens 2002 EM / MLLS + 偏差校正校準（Alexandari 2020，arXiv 1901.06852）。
問題：f3 用全域排名混合後取全域前 K，但各場地 hotspot 盛行率不同；EM 估計每個場地的先驗再調整後驗，可改變「跨場地」的取片順序。
離線協定（上色訓練真標籤，只評估）：留一場地（G01…G10）：其他場地擬合 logistic(y | rank dt, rank pvhsd, rank hsa_r0[, rank pvpanel_v2]) → 校準機率；
  在留出場地用 EM 估先驗 π_t（不看標籤）→ 調整後驗。全部場地合併後比較：f3（排名平均）、校準 p、EM 調整 p'、oracle（真盛行率）的合併 AP 與合併前 K 命中率。
用法：python conan_labelshift_eval.py
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from mix_scores import pct_rank
import fork3_tail_eval as FT
import quad_refine as Q
from conan_card_eval import img_ids


def em_prior(p, pis, it=200):
    pt = pis
    for _ in range(it):
        a = pt / pis * p; b = (1 - pt) / (1 - pis) * (1 - p); q = a / (a + b); new = q.mean()
        if abs(new - pt) < 1e-7:
            break
        pt = new
    return pt, q


def adjust(p, pis, pt):
    a = pt / pis * p; b = (1 - pt) / (1 - pis) * (1 - p); return a / (a + b)


def main():
    S, y, fold = FT.load(); img = img_ids(); g = Q.groups(); site = np.array([g.get(i, "?") for i in img])
    R = {k: pct_rank(v) for k, v in S.items()}
    for feats in (("dt", "pvhsd", "hsa_r0"), ("dt", "pvhsd", "hsa_r0", "pvpanel_v2")):
        X = np.column_stack([R[k] for k in feats]); base = X.mean(1)
        p = np.zeros(len(y)); pe = np.zeros(len(y)); po = np.zeros(len(y))
        print("\n特徵 %s" % "+".join(feats))
        for s_ in sorted(set(site)):
            te = site == s_; tr = ~te
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr]); pis = y[tr].mean()
            p[te] = lr.predict_proba(X[te])[:, 1]
            pt, q = em_prior(p[te], pis); pe[te] = q; po[te] = adjust(p[te], pis, max(y[te].mean(), 1e-4))
            print("  場地 %-4s 面板 %5d 真盛行率 %.4f｜來源 %.4f｜EM 估 %.4f" % (s_, te.sum(), y[te].mean(), pis, pt))
        for nm, s in (("排名平均", base), ("校準 p", p), ("EM 調整 p'", pe), ("oracle 先驗", po)):
            hits = [int(y[np.argsort(-s, kind="stable")[:K]].sum()) for K in (100, 200, 300, 400)]
            print("  %-10s 合併 AP %.3f｜前 100/200/300/400 命中 %s" % (nm, FT.ap(y, s), hits))


if __name__ == "__main__":
    main()
