# -*- coding: utf-8 -*-
"""外緣 / 分界分開留邊（10/27）。
fgclip（Codex）：每片 = 擁有的前景像素（最近中心分配）的凸包，再整圈往外 pad（IR 1.0、EO 0.5）。
誤差分析：IR 錯誤像素 76% 是「預測多出、GT 沒有」→ 整圈 pad 在外緣和分界的最佳值可能不同。
這裡：擁有的前景像素 →
  外緣擴 k px：只往背景（非前景）像素長（GT 外框常略超出前景）
  分界擴 j px：只往鄰片擁有的像素長（允許和鄰片重疊）
  → 凸包 → 小數 pad pf
驗證同 geom_fg_refine_val（104 張 val_ids、官方 TIoU）。
用法：python geom_pad2_val.py
"""
import os, pickle, sys, json, itertools
import numpy as np
import cv2
sys.path.insert(0, __import__("ext_path").ext("codex_src", r"D:\codextaiyang\src"))
from fg_refine import foreground, _rasterize_nearest, _region_polygon
from tiou_metric import f1_single_class
from geom_fg_refine_val import poly_v2, load_gt, imread, THR, SRC

CACHE = __import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl")
DISK = {r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)) for r in (1, 2, 3)}


def refine2(img, polys, k, j, pf, thr=20):
    h, w = img.shape[:2]
    fg = foreground(img, thr)
    lab = _rasterize_nearest(polys, (h, w))
    own = np.where(fg, lab, 0)
    out = []
    for i in range(len(polys)):
        m = own == i + 1
        if not m.any():
            continue
        x = m.copy()
        if k:
            x |= cv2.dilate(m.astype(np.uint8), DISK[k]).astype(bool) & ~fg
        if j:
            x |= cv2.dilate(m.astype(np.uint8), DISK[j]).astype(bool) & fg & (own > 0) & (own != i + 1)
        q = _region_polygon(x, pad=pf)
        if q:
            out.append(q)
    return out


def main():
    raw = pickle.load(open(CACHE, "rb"))
    imgs = {}
    res = []
    for mod in ("IR", "EO"):
        base = {}
        for (m, i), objs in raw.items():
            if m == mod:
                keep = [o for o in objs if o["conf"] >= THR[o["label"]]]
                base[i] = [p for p in (poly_v2(o["xy"], mod) for o in keep) if p is not None]
                imgs[(mod, i)] = imread(os.path.join(SRC, "9_16_train_set", "train", mod, "image", i + ".jpg"))
        gt = {i: load_gt(mod, i) for i in base}
        grid = [(k, j, pf) for k in (0, 1, 2) for j in (0, 1) for pf in (0.0, 0.5, 1.0)]
        for k, j, pf in grid:
            pred = {i: refine2(imgs[(mod, i)], base[i], k, j, pf) for i in base}
            f1, R, P, nP, nG = f1_single_class(pred, gt)
            res.append(dict(mod=mod, k=k, j=j, pf=pf, F1=f1, R=R, P=P))
            print("%s 外緣 %d 分界 %d pad %.1f | F1 %.4f  R %.4f  P %.4f" % (mod, k, j, pf, f1, R, P), flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "geom_pad2_val.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
