# -*- coding: utf-8 -*-
"""從測試集的偽彩色 IR 估計熱像調色盤（灰階 -> RGB 的查表），用來把訓練集灰階 IR 變成假彩色。

做法：收集所有偽彩色測試圖的前景像素，依亮度分成 256 格，每格取顏色中位數，
再做平滑，得到 palette.npy（256x3, BGR）。
用法：python palette.py   -> 產生 palette.npy 與 palette_preview.jpg
"""
import glob, os
import cv2
import numpy as np
from ir_color import is_pseudocolor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def build():
    pix = []
    for p in sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", "IR", "image", "*.jpg"))):
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if not is_pseudocolor(im):
            continue
        px = im.reshape(-1, 3)
        px = px[px.max(1) > 20]                      # 去掉黑色背景
        pix.append(px[np.random.RandomState(0).choice(len(px), min(len(px), 20000), replace=False)])
    pix = np.concatenate(pix).astype(np.float32)
    lum = pix @ np.array([0.114, 0.587, 0.299], np.float32)   # BGR 的亮度
    lut = np.zeros((256, 3), np.float32)
    have = np.zeros(256, bool)
    for v in range(256):
        sel = pix[np.abs(lum - v) < 1.5]
        if len(sel) >= 20:
            lut[v] = np.median(sel, 0)
            have[v] = True
    # 缺的格子用內插補齊，再平滑
    xs = np.where(have)[0]
    for c in range(3):
        lut[:, c] = np.interp(np.arange(256), xs, lut[xs, c])
        lut[:, c] = np.convolve(np.pad(lut[:, c], 4, mode="edge"), np.ones(9) / 9, mode="valid")
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    np.save(os.path.join(HERE, "palette.npy"), lut)
    strip = np.repeat(lut[None], 40, 0)
    cv2.imencode(".jpg", cv2.resize(strip, (512, 40), interpolation=cv2.INTER_NEAREST))[1].tofile(
        os.path.join(HERE, "tools", "palette_preview.jpg"))
    print("palette: 亮度範圍 %d~%d 有實際樣本" % (xs.min(), xs.max()))


if __name__ == "__main__":
    build()
