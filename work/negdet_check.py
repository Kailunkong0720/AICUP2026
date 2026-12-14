# -*- coding: utf-8 -*-
"""「偵測器反向」假設檢查（10/21 晚上）。

排行榜：主版本 + 外部資料偵測器 v1（det_v1~，權重 1/7）換 93 片 → hotspot −0.028；remap 版 −0.031。
反推：邊界附近「v1 喜歡」的面板約 1 成是真的、「v1 不喜歡」的約 45% 是真的 → v1 在彩色測試集和比賽標註反相關。
反過來用（neg_det_v1 = −det_v1）：把名單內 v1 喜歡的換成名單外 v1 不喜歡的。
這裡只模擬換進 / 換出的面板（篩選工具對它是循環論證，已知假 / 已知真本來就由 v1 定義，只能靠排行榜驗證）。
用法：python negdet_check.py
"""
import numpy as np
from screen import _load, select, screen, BASE

C = _load()
d, keys, B = C["d"], C["keys"], C["B"]
for k, j in keys:
    o = d[k][j]
    o["neg_det_v1"] = -o["det_v1"]
    o["neg_det_r9"] = -o["det_sw_ext_hot_m_90_170"]
v1 = np.array([d[k][j]["det_v1"] for k, j in keys])
print("det_v1：彩色面板 %d 片中 > 0 的有 %d 片；主版本 900 片中 > 0 的有 %d 片" % (
    len(keys), (v1 > 0).sum(), sum(d[k][j]["det_v1"] > 0 for k, j in B)))


def desc(S, name):
    q = np.median([d[k][j]["q38_avg3"] for k, j in S]) if S else float("nan")
    sp = np.mean([d[k][j].get("spot", 0) > 0.5 for k, j in S]) if S else float("nan")
    dv = np.mean([d[k][j]["det_v1"] > 0 for k, j in S]) if S else float("nan")
    kn = np.median([d[k][j]["an_knn"] for k, j in S]) if S else float("nan")
    print("   %-6s %3d 片：v1 有偵測 %.0f%%｜Qwen3.8 中位數 %.3f｜an_knn 中位數 %.2f｜亮點主導 %.0f%%" % (name, len(S), 100 * dv, q, kn, 100 * sp))


for f in ("neg_det_v1~", "neg_det_r9~"):
    for w in (0.5, 1.0):
        S = select(dict(BASE, **{f: w}))
        print("%s w%g" % (f, w))
        screen(dict(BASE, **{f: w}), "  篩選（循環，只看是否 0）")
        desc(S - B, "換進"); desc(B - S, "換出")
