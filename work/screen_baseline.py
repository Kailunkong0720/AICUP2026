# -*- coding: utf-8 -*-
"""screen.py 的基準：已知假 / 已知真集中在主版本邊界附近，任何改動都會換進一些已知假。
這裡算「沒有資訊的改動」換進多少已知假，作為比較基準：
  ① 隨機欄位：加一個和任何東西都無關的隨機分數（權重 w，與新欄位相同的加法方式）
  ② 邊界下方：主版本 mix 第 901～900+n 名（「直接多選下一批」）
新判斷者要比基準少換進已知假，才算帶來新資訊。
用法：python screen_baseline.py
"""
import numpy as np
from screen import _load, screen, BASE
from mix_scores import pct_rank

C = _load()
d, keys = C["d"], C["keys"]
rng = np.random.RandomState(0)
for s in range(5):
    x = rng.rand(len(keys))
    for (k, j), v in zip(keys, x):
        d[k][j]["_rnd%d" % s] = float(v)
print("① 隨機欄位（5 次）")
res = {}
for w in (0.5, 1.0, 1.5):
    r = [screen(dict(BASE, **{"_rnd%d" % s: w}), "隨機 seed%d w%g" % (s, w)) for s in range(5)]
    n, f, t = np.mean(r, 0)
    res[w] = (n, f, t)
    print("   → w%g 平均：換 %.0f｜換進∩已知假 %.1f（%.0f%%）｜換出∩已知真 %.1f" % (w, n, f, 100 * f / n, t))

print("② 主版本邊界下方 / 上方")
ws = np.array(list(BASE.values())) / sum(BASE.values())
mix = sum(w * pct_rank(np.array([d[k][j][f] for k, j in keys])) for f, w in zip(BASE, ws))
order = np.argsort(-mix)
for n in (60, 125, 190):
    below = {keys[i] for i in order[900:900 + n]}
    above = {keys[i] for i in order[900 - n:900]}
    print("   第 901～%d 名：已知假 %d（%.0f%%）｜第 %d～900 名：已知真 %d" % (
        900 + n, len(below & C["lf"]), 100 * len(below & C["lf"]) / n, 901 - n, len(above & C["lt"])))
