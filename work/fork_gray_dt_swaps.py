# -*- coding: utf-8 -*-
"""fork（11/27 晚）：灰階近拍 GDT 的改良版 —— 規則完全同 work/gray_dt_swaps.py（主線），只把 dt 換成
「面板峰值（max 或 p99.8）− 同圖面板中位數的中位數」÷「整張圖可見動態範圍 G99.5 − G0」。
離線三場地（fork_gdt_val.py，OOF）0.75 gbest8 + 0.25 dt：fold 1 近拍 F1 .954（現行 GDT）→ max/range .980、p998/range .982；
fold 2 .712 → .747 / .711；密集 fold 0 也比現行 GDT 好（.650 → .81）但仍輸 gbest8（.951）→ 和 GDT 一樣只用在近拍。
用法：python fork_gray_dt_swaps.py base=<提交檔> out=<輸出> [peak=max|p998] [w=0.25] [cap=2]
"""
import os, sys
import numpy as np
import cv2
import gray_dt_swaps as G

PEAK = {"max": 100.0, "p998": 99.8}
_Q = [100.0]


def dt_boxes_range(path, polys):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    Gr = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); nb = img.astype(np.int32).sum(2) >= 30
    gv = Gr[nb]
    g0 = float(np.percentile(gv, 1)) if gv.size else 0.0
    g995 = float(np.percentile(gv, 99.5)) if gv.size else 255.0
    med, pk = [], []
    for p in polys:
        m = np.zeros(Gr.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(p)).astype(np.int32)], 1)
        v = Gr[m.astype(bool)]
        med.append(np.median(v) if v.size else np.nan); pk.append(np.percentile(v, _Q[0]) if v.size else np.nan)
    med, pk = np.array(med), np.array(pk); gn = np.nanmedian(med)
    return np.nan_to_num((pk - gn) / max(g995 - g0, 5.0), nan=-9)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    _Q[0] = PEAK[o.get("peak", "max")]
    G.dt_boxes = dt_boxes_range
    G.main(o["base"], o["out"], float(o.get("w", 0.25)), int(o.get("cap", 2)))
