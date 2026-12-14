# -*- coding: utf-8 -*-
"""彩色 hotspot：文獻的「和鄰近面板比」規則（11/25；PV 熱像文獻分身）。
來源：Bommes 2022（T_rel = 面板 Tmax − 鄰近面板 Tmax 中位數，Sh / Cs+ / Cm+ AUROC 99+）、Dotenco 2016（同圖離群檢定：
面板中位數 / 格子中位數 / 長軸投影）、Corley CVPRW 2025（格子最大 − 中位數比鄰近高）、IEC TS 62446-3 業界圖樣（單片 / 少數電池、1/3 子串、整片；
接線盒小熱點不算 → 熱區至少約 1 個電池片）。
彩色圖先轉灰階（亮度沿調色盤色相路徑單調，11/25 已查）→ 面板拉正 64×96、裁掉外圍 5%：
  pmax = 第 98 百分位、pmed = 中位數、cell = 3×6 格子中位數的最大值 − pmed、strip = 短邊三等分最熱一條 − 其他兩條平均、
  area = 高於「鄰居中位數的中位數 + 2 × 鄰居 MAD」的像素比例（< 1/60 面板視為 0：小於一個電池片）
每個特徵對「同張圖最近 8 片面板」算穩健 z = (x − 鄰居中位數) / (1.4826 × 鄰居 MAD + ε)，總分 = 五個 z 百分位排名平均。
輸出 work/nb_rules_scores.json（同 syn_hot_scores.json 格式；另存各特徵 z 在 nb_rules_feats.json）。
用法：python nb_rules.py
"""
import json, os
import numpy as np
import hotspot_cls as H
from color_view_nms import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def feats(c):
    h, w = c.shape
    c = c[int(.05 * h):h - int(.05 * h), int(.05 * w):w - int(.05 * w)]
    h, w = c.shape
    pmed = float(np.median(c))
    cells = [np.median(c[i * h // 6:(i + 1) * h // 6, j * w // 3:(j + 1) * w // 3]) for i in range(6) for j in range(3)]
    strips = [float(np.median(c[:, j * w // 3:(j + 1) * w // 3])) for j in range(3)]
    s = sorted(strips)
    return float(np.percentile(c, 98)), pmed, max(cells) - pmed, s[2] - (s[0] + s[1]) / 2, c


def main():
    H.set_crop(64, 96); H.set_margin(0.0)
    T = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    out, F = {}, {}
    for k in sorted(T):
        js = [j for j, o in enumerate(T[k]) if o.get("color")]
        if not js:
            continue
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        P = [T[k][j]["points"] for j in js]
        ctr = np.array([np.asarray(p, float).mean(0) for p in P])
        V = [feats(H.warp_panel(gray, p).astype(np.float32)) for p in P]
        pmax = np.array([v[0] for v in V]); pmed = np.array([v[1] for v in V])
        cell = np.array([v[2] for v in V]); strip = np.array([v[3] for v in V])
        n = len(js); Z = np.zeros((n, 5))
        for i in range(n):
            d = np.linalg.norm(ctr - ctr[i], axis=1); d[i] = np.inf
            nb = np.argsort(d)[:min(8, n - 1)] if n > 1 else []
            if len(nb) == 0:
                continue
            nm = np.median(pmed[nb]); mad = 1.4826 * np.median(np.abs(pmed[nb] - nm)) + 1.0
            area = float((V[i][4] > nm + 2 * mad).mean())
            area = 0.0 if area < 1 / 60 else area
            for t, x in enumerate((pmax, pmed, cell, strip)):
                m = np.median(x[nb]); md = 1.4826 * np.median(np.abs(x[nb] - m)) + 1e-3 + 0.5
                Z[i, t] = (x[i] - m) / md
            Z[i, 4] = area
        for i, j in enumerate(js):
            F.setdefault(k, {})[str(j)] = [round(float(z), 4) for z in Z[i]]
    keys = [(k, j) for k in sorted(F) for j in F[k]]
    A = np.array([F[k][j] for k, j in keys])
    sc = np.mean([pct_rank(A[:, t]) for t in range(5)], 0)
    for (k, j), v in zip(keys, sc):
        out.setdefault(k, {})[j] = round(float(v), 5)
    json.dump(out, open(os.path.join(HERE, "nb_rules_scores.json"), "w", encoding="utf-8"))
    json.dump(F, open(os.path.join(HERE, "nb_rules_feats.json"), "w", encoding="utf-8"))
    for t, nm in enumerate(("z_pmax", "z_pmed", "z_cell", "z_strip", "area")):
        sub = {k: {j: F[k][j][t] for j in F[k]} for k in F}
        json.dump(sub, open(os.path.join(HERE, "nb_%s.json" % nm), "w", encoding="utf-8"))
    print("→ nb_rules_scores.json（%d 片）" % len(keys))


if __name__ == "__main__":
    main()
