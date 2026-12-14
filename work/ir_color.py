# -*- coding: utf-8 -*-
"""IR 偽彩色處理。

訓練集的 IR 全是灰階，但測試集約 3 成是偽彩色（ironbow：暗紫 -> 紅 -> 橘 -> 黃白）。
這類調色盤的亮度和溫度大致單調對應，所以轉成亮度、再把前景拉伸到和訓練集灰階 IR 相近的範圍。
"""
import cv2
import numpy as np


def is_pseudocolor(img_bgr):
    small = cv2.resize(img_bgr, (160, 128)).astype(np.int32)
    return np.abs(small[..., 2] - small[..., 0]).mean() > 15


def to_gray_like_train(img_bgr):
    """偽彩色 -> 3 通道灰階（和訓練集灰階 IR 的分布相近）。黑色背景保持黑色。"""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fg = g[g > 10]
    lo, hi = np.percentile(fg, [1, 99.5]) if fg.size > 100 else (0.0, 255.0)
    out = np.clip((g - lo) / (hi - lo + 1e-6) * 170 + 50, 0, 255)
    out[g <= 10] = 0
    return cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def normalize_ir(img_bgr):
    return to_gray_like_train(img_bgr) if is_pseudocolor(img_bgr) else img_bgr


_PALETTE = None


def colorize(img_bgr, rng=np.random):
    """灰階 IR -> 假的偽彩色（用 palette.py 從測試集估出的調色盤）。
    前景亮度隨機拉伸到調色盤的一段範圍，模擬熱像儀自動調整色階；黑色背景保持黑色。"""
    global _PALETTE
    if _PALETTE is None:
        import os
        _PALETTE = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "palette.npy"))
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fg = g[g > 10]
    lo, hi = np.percentile(fg, [1, 99.5]) if fg.size > 100 else (0.0, 255.0)
    a, b = rng.uniform(10, 70), rng.uniform(210, 255)
    idx = np.clip((g - lo) / (hi - lo + 1e-6) * (b - a) + a, 0, 255).astype(np.uint8)
    out = _PALETTE[idx]
    out[g <= 10] = 0
    return out


if __name__ == "__main__":
    # 預覽：python ir_color.py out.jpg  -> 左原圖、右轉換後
    import glob, os, sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), 1)
    rows = []
    for n in ("001", "011", "028"):
        im = rd(os.path.join(root, "9_30_test_set", "test", "IR", "image", "test_%s.jpg" % n))
        rows.append(np.hstack([cv2.resize(im, (400, 320)), cv2.resize(normalize_ir(im), (400, 320))]))
    tr = rd(sorted(glob.glob(os.path.join(root, "9_16_train_set", "train", "IR", "image", "*.jpg")))[500])
    rows.append(np.hstack([cv2.resize(tr, (400, 320)), np.zeros((320, 400, 3), np.uint8)]))
    cv2.imencode(".jpg", np.vstack(rows))[1].tofile(sys.argv[1])
