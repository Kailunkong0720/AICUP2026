# -*- coding: utf-8 -*-
"""由官方訓練集的 IR 影像產生 work/color_val/IR（以測試集色盤上色的訓練影像，亂數種子 0）。與 make_color_ir.py 的輸出相同，但不需要先建立 datasets_all。
用法：python make_color_val.py [out=color_val/IR]"""
import glob, os, sys
import cv2
import numpy as np
from ir_color import colorize
HERE = os.path.dirname(os.path.abspath(__file__)); o = dict(a.split("=", 1) for a in sys.argv[1:]); D = os.path.join(HERE, o.get("out", "color_val/IR")); os.makedirs(D, exist_ok=True); rng = np.random.RandomState(0)
F = sorted(glob.glob(os.path.join(os.path.dirname(HERE), "9_16_train_set", "train", "IR", "image", "*.jpg"))); assert len(F) == 1046, "訓練集 IR 影像應為 1,046 張，目前 %d 張" % len(F)
for f in F:
    cv2.imencode(".jpg", colorize(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR), rng), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(D, os.path.basename(f)))
print("→", D, len(F), "張")
