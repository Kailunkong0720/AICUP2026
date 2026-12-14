# -*- coding: utf-8 -*-
"""12/2 主線：彩色面板「電池片網格」熱型態特徵（依 IEC TS 62446-3 異常類型：單電池片熱斑、多電池片、子串 / 旁路二極體、整片偏熱）。
每片彩色面板：色階位置圖（normalize_ir 灰階）→ 依面板最小外接旋轉矩形拉正成 48×96（長邊直立）→ 6×12 網格（每格 8×8）取格平均。
相對溫差尺度同 dt_feats：rel(x) = (x − G_n) / (G_n − G_0)（G_n = 同圖面板中位數的中位數，G_0 = 非黑像素 1 百分位）。
特徵（全部是 rel 尺度）：
  cg_max / cg_2nd       最熱 / 第二熱格 − 面板格中位數
  cg_n15 / cg_n30       比面板格中位數高 0.15 / 0.30 的格數
  cg_strip              三條直向子串（各 2 欄）平均的最大 − 最小（旁路二極體導通 → 整條偏熱）
  cg_half               上下半部平均差的絕對值
  cg_edge               底列 / 頂列 / 左右欄的最熱格 − 面板格中位數（接線盒、邊緣熱點）
  cg_mean_nb            面板平均 − 最近 8 片面板平均（整片偏熱）
  cg_std                格平均的標準差
輸出 work/cell_grid_feats.json（{影像: {面板: {特徵: 值}}}）
用法：python cell_grid_feats.py
"""
import json, os
import numpy as np
import cv2
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
W, H = 48, 96


def warp(G, pts):
    r = cv2.minAreaRect(np.asarray(pts, np.float32)); box = cv2.boxPoints(r)
    # 讓長邊直立：依邊長排序四點
    e01 = np.linalg.norm(box[0] - box[1]); e12 = np.linalg.norm(box[1] - box[2])
    if e01 > e12:
        box = np.roll(box, -1, axis=0)
    # box[0]→box[1] 為短邊
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    src = np.array([box[0], box[1], box[2], box[3]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(G, M, (W, H), flags=cv2.INTER_AREA)


def main():
    import color_base
    d, keys, sel, by = color_base.load()
    out = {}
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
        G = cv2.cvtColor(normalize_ir(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
        nb = img.astype(np.int32).sum(2) >= 30; g0 = float(np.percentile(G[nb], 1)) if nb.any() else 0.0
        js = by[k]; grids, cen, means = [], [], []
        for j in js:
            p = warp(G, sel[k][j]["points"]); g = p.reshape(12, 8, 6, 8).mean(axis=(1, 3))   # 12 列 × 6 欄
            grids.append(g); cen.append(np.asarray(sel[k][j]["points"], float).mean(0)); means.append(float(g.mean()))
        gn = float(np.median([np.median(g) for g in grids])); den = max(gn - g0, 5.0)
        cen = np.array(cen); means = np.array(means); res = {}
        for n, j in enumerate(js):
            g = (grids[n] - gn) / den; med = float(np.median(g)); dz = g - med; flat = np.sort(dz.ravel())
            strips = [g[:, c:c + 2].mean() for c in (0, 2, 4)]
            edge = max(dz[0].max(), dz[-1].max(), dz[:, 0].max(), dz[:, -1].max())
            dd = np.linalg.norm(cen - cen[n], axis=1); nbh = np.argsort(dd)[1:9]
            res[str(j)] = dict(cg_max=round(float(flat[-1]), 4), cg_2nd=round(float(flat[-2]), 4),
                               cg_n15=int((dz > 0.15).sum()), cg_n30=int((dz > 0.30).sum()),
                               cg_strip=round(float(max(strips) - min(strips)), 4), cg_half=round(float(abs(g[:6].mean() - g[6:].mean())), 4),
                               cg_edge=round(float(edge), 4), cg_mean_nb=round(float((means[n] - (means[nbh].mean() if len(nbh) else means[n])) / den), 4),
                               cg_std=round(float(g.std()), 4))
        out[k] = res
    json.dump(out, open(os.path.join(HERE, "cell_grid_feats.json"), "w"))
    print("影像 %d → cell_grid_feats.json" % len(out))


if __name__ == "__main__":
    main()
