# -*- coding: utf-8 -*-
"""彩色 hotspot 的「整張圖」層級訊號檢查（11/5，參考 MIL：包的層級標籤）。
假設：標註者只在部分畫面標 hotspot（多視角實驗已知彩色 GT 跨畫面不一致）。如果成立，同一張圖裡的已知真 / 假會明顯集中：
有已知真的圖，其他面板也較可能真。檢查方法：對「同圖至少 2 片已知面板」的影像算同圖一致率，和打亂同名次區間標籤的虛無分佈比（排列檢定）。
再做留一估計：用同圖其他已知面板的真比例，預測這片的真假，算 AUC；有訊號才值得做整張圖層級的名額重分配。
用法：python color_bag.py
"""
import collections
import numpy as np
import color_pu as CP
from hotspot_cls import auc


def stat(by_img, lab):
    """同圖配對一致率（只算至少 2 片的圖）。"""
    same = tot = 0
    for ids in by_img.values():
        v = lab[ids]; n = len(v); p = int(v.sum())
        same += p * (p - 1) / 2 + (n - p) * (n - p - 1) / 2; tot += n * (n - 1) / 2
    return same / max(tot, 1)


def loo(by_img, lab):
    y, s = [], []
    for ids in by_img.values():
        v = lab[ids]
        for n in range(len(v)):
            y.append(v[n]); s.append((v.sum() - v[n]) / (len(v) - 1))
    return auc(np.array(y, int), np.array(s)), len(y)


def main():
    I = CP.base_info(); keys, mrank = I["keys"], I["mrank"]
    idx = {kj: n for n, kj in enumerate(keys)}
    kf = set().union(*[f for f, _ in I["groups"].values()]); kt = set().union(*[t for _, t in I["groups"].values()])
    known = [x for x in kt ^ kf if x in idx]
    lab = np.array([x in kt for x in known], int); rk = np.array([mrank[idx[x]] for x in known])
    imgs = collections.defaultdict(list)
    for n, (k, _) in enumerate(known):
        imgs[k].append(n)
    multi = {k: v for k, v in imgs.items() if len(v) >= 2}
    print("已知面板 %d（真 %d）分布在 %d 張圖；同圖 ≥2 片的圖 %d 張、含 %d 片" % (len(known), lab.sum(), len(imgs), len(multi), sum(map(len, multi.values()))))
    obs = stat(multi, lab); a, n = loo(multi, lab)
    bins = np.digitize(rk, [300, 600, 800, 900, 1000, 1100, 1250, 1400, 2000])
    rng = np.random.RandomState(0); null, nulla = [], []
    for _ in range(2000):
        p = lab.copy()
        for b in np.unique(bins):                  # 只在相同名次區間內打亂，排除「名次高的圖本來就多真」
            m = np.where(bins == b)[0]; p[m] = rng.permutation(p[m])
        null.append(stat(multi, p)); nulla.append(loo(multi, p)[0])
    null, nulla = np.array(null), np.array(nulla)
    print("同圖一致率 %.3f；虛無 %.3f ± %.3f；單尾 p = %.4f" % (obs, null.mean(), null.std(), (null >= obs).mean()))
    print("用同圖其他已知面板預測：AUC %.3f（%d 片）；虛無 %.3f ± %.3f；單尾 p = %.4f" % (a, n, nulla.mean(), nulla.std(), (nulla >= a).mean()))
    # 依每張圖的已知真比例分組：看主版本選在這些圖的片數
    cur = I["cur"]; ncur = collections.Counter(k for k, _ in cur)
    high = [k for k, v in multi.items() if lab[v].mean() >= .75]; low = [k for k, v in multi.items() if lab[v].mean() <= .25]
    print("已知多半真的圖 %d 張（平均選 %.1f 片）；已知多半假的圖 %d 張（平均選 %.1f 片）" % (len(high), np.mean([ncur[k] for k in high]) if high else 0, len(low), np.mean([ncur[k] for k in low]) if low else 0))


if __name__ == "__main__":
    main()
