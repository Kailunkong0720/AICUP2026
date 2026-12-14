# -*- coding: utf-8 -*-
"""彩色 IR 面板「熱塊形狀」物理特徵（10/21 晚上，依已知真 / 已知假對照圖的觀察事先定義，不擬合）。

觀察：已知真多半是「邊界清楚、接近調色盤最熱端（白）的實心小熱塊」；已知假多半是
  ① 很小又不夠亮的點、② 整片偏暖沒有集中熱點、③ 環狀 / 橢圓光暈（反光）。
每片面板（偽彩色 → 溫度索引 0～255，ir_color.normalize_ir；外框內縮 8% 避開邊框）：
  sp_peak   = 熱點峰值（3×3 平均後最大值）在同圖所有面板像素中的百分位（越接近白越高）
  sp_con    = (峰值 − 面板中位數) / 同圖面板像素標準差
  sp_area   = 峰值所在熱塊（> 中位數 + 0.5 × (峰值 − 中位數)）的面積 / 面板面積
  sp_solid  = 熱塊面積 / 熱塊填滿內部空洞後的面積（環狀反光 < 1）
  sp_score  = sp_con × sp_solid × 面積適中項（面積 0.3%～8% 為 1，過小 / 過大遞減）
用法：python spot_shape.py   → 合併欄位到 preds_test_tta.json（先寫 side 檔）
"""
import json, os
import cv2
import numpy as np
from hotspot_cls import read_gray
from vlm_hotspot import image_path

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("sp_peak", "sp_con", "sp_area", "sp_solid", "sp_score")


def panel_mask(shape, poly, shrink=0.08):
    p = np.asarray(poly, np.float32)
    c = p.mean(0)
    p = c + (p - c) * (1 - shrink)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [p.astype(np.int32)], 1)
    return m


def area_term(a):
    if a < 0.003:
        return a / 0.003
    if a > 0.08:
        return max(0.0, 1 - (a - 0.08) / 0.25)
    return 1.0


def main():
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    out = {f: [] for f in FIELDS}
    keys = [k for k, v in d.items() if any(o.get("color") for o in v)]
    for n, k in enumerate(keys):
        g = read_gray(image_path(k)).astype(np.float32)
        gb = cv2.blur(g, (3, 3))
        js = [j for j, o in enumerate(d[k]) if o.get("color")]
        masks = [panel_mask(g.shape, d[k][j]["points"]) for j in js]
        allpix = np.concatenate([g[m > 0] for m in masks if m.sum() > 0])
        srt = np.sort(allpix)
        istd = float(allpix.std() + 1e-3)
        for j, m in zip(js, masks):
            v = g[m > 0]
            if v.size < 20:
                vals = (0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                med = float(np.median(v))
                bm = np.where(m > 0, gb, -1)
                peak = float(bm.max())
                py, px = np.unravel_index(np.argmax(bm), bm.shape)
                thr = med + 0.5 * (peak - med)
                hot = ((g > thr) & (m > 0)).astype(np.uint8)
                nl, lab = cv2.connectedComponents(hot)
                blob = (lab == lab[py, px]).astype(np.uint8) if hot[py, px] else hot
                area = float(blob.sum()) / float(m.sum())
                cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                filled = np.zeros_like(blob)
                cv2.drawContours(filled, cnts, -1, 1, -1)
                solid = float(blob.sum()) / max(1.0, float(filled.sum()))
                pk = float(np.searchsorted(srt, peak)) / len(srt)
                con = (peak - med) / istd
                vals = (pk, con, area, solid, con * solid * area_term(area))
            for f, x in zip(FIELDS, vals):
                out[f].append([k, j, round(float(x), 5)])
        if (n + 1) % 50 == 0:
            print("  %d / %d 張" % (n + 1, len(keys)), flush=True)
    for f, vals in out.items():
        json.dump({"field": f, "values": vals}, open(os.path.join(HERE, "side_%s.json" % f), "w", encoding="utf-8"))
    print("wrote side_sp_*.json（%d 片）" % len(out["sp_peak"]))


if __name__ == "__main__":
    main()
