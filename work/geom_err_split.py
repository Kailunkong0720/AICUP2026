# -*- coding: utf-8 -*-
"""fgclip 外框的剩餘誤差在哪裡？（10/27）
對 104 張驗證圖：把 fgclip 預測外框和 GT 都畫成標籤圖（每個像素屬於哪一片），
錯誤像素（GT 片 ≠ 預測片）分成：
  外緣   ：距離黑色背景 ≤ 2 px（面板外緣的位置誤差）
  分界   ：前景內部、距離背景 > 2 px（相鄰面板之間的分界線放錯位置）
  漏抓 / 多抓：GT 有、預測完全沒有（或反之）
另外算「完美分界」上限：預測外框以 GT 的分界重新切（只保留預測的外緣）時的 F1。
用法：python geom_err_split.py
"""
import os, pickle, sys
import numpy as np
import cv2
sys.path.insert(0, __import__("ext_path").ext("codex_src", r"D:\codextaiyang\src"))
from fg_refine import refine_image, foreground
from tiou_metric import f1_single_class
from geom_fg_refine_val import poly_v2, load_gt, imread, THR, SRC

CACHE = __import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl")


def labmap(polys, shape):
    lab = np.zeros(shape, np.int32)
    for i, p in enumerate(polys):
        cv2.fillPoly(lab, [np.round(np.asarray(p, np.float32) * 4).astype(np.int32)], i + 1, shift=2)
    return lab


def main():
    raw = pickle.load(open(CACHE, "rb"))
    for mod, pad in (("IR", 1.0), ("EO", 0.5)):
        tot = {"outer": 0, "seam": 0, "miss": 0, "extra": 0, "fg": 0}
        for (m, i), objs in raw.items():
            if m != mod:
                continue
            keep = [o for o in objs if o["conf"] >= THR[o["label"]]]
            polys = [p for p in (poly_v2(o["xy"], mod) for o in keep) if p is not None]
            img = imread(os.path.join(SRC, "9_16_train_set", "train", mod, "image", i + ".jpg"))
            ref = [p for p in refine_image(img, polys, None, mode="clip", thr=20, pad=pad, overlap="nearest") if p is not None]
            gt = [g if len(g) > 2 else [[g[0][0], g[0][1]], [g[1][0], g[0][1]], [g[1][0], g[1][1]], [g[0][0], g[1][1]]] for g in load_gt(mod, i)]
            h, w = img.shape[:2]
            fg = foreground(img, 20)
            near_bg = cv2.dilate((~fg).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            G, P = labmap(gt, (h, w)), labmap(ref, (h, w))
            # 每個預測片對應到重疊最多的 GT 片
            pairs = {}
            idx = (G > 0) & (P > 0)
            if idx.any():
                cnt = np.bincount((G[idx] * (len(ref) + 1) + P[idx]).ravel())
                for code in np.nonzero(cnt)[0]:
                    g, p = divmod(code, len(ref) + 1)
                    if cnt[code] > pairs.get(p, (0, 0))[1]:
                        pairs[p] = (g, cnt[code])
            pmap = np.zeros(len(ref) + 1, np.int32)
            for p, (g, _) in pairs.items():
                pmap[p] = g
            Pg = pmap[P]                                   # 預測像素換成「對應的 GT 片」編號
            err = Pg != G
            tot["fg"] += int((G > 0).sum())
            tot["miss"] += int((err & (G > 0) & (P == 0)).sum())
            tot["extra"] += int((err & (G == 0) & (P > 0)).sum())
            both = err & (G > 0) & (P > 0)
            tot["outer"] += int((both & near_bg).sum())
            tot["seam"] += int((both & ~near_bg).sum())
        e = tot["miss"] + tot["extra"] + tot["outer"] + tot["seam"]
        print("%s：錯誤像素占 GT 面積 %.2f%%；其中 漏（GT 有預測無）%.0f%%、多（預測有 GT 無）%.0f%%、外緣錯片 %.0f%%、分界錯片 %.0f%%" % (
            mod, 100 * e / tot["fg"], 100 * tot["miss"] / e, 100 * tot["extra"] / e, 100 * tot["outer"] / e, 100 * tot["seam"] / e))


if __name__ == "__main__":
    main()
