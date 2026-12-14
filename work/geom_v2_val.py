# -*- coding: utf-8 -*-
"""前景引導外框改良的延伸驗證（10/27；建立在 Codex 的 D:\\codextaiyang\\src\\fg_refine.py 上，只讀不改）。

Codex 的 fgclip（已上傳）= 預測外框 ∩ 前景 → 凸包 + pad（IR 1.0、EO 0.5），重疊用最近中心。只會往內修。
這裡加測：
  partition r  ：外框外 r px 內的前景像素也分給最近的外框（外框可往外長到真正邊界）
  +add         ：沒被任何外框覆蓋的前景連通區塊（面積 ≥ a × 同圖面板中位數）→ 新增一片（凸包）
  +split       ：一個外框擁有兩個以上大前景區塊時，拆成多片（每塊面積 ≥ s × 中位數）
驗證：104 張 val_ids（正式 runs/IR、runs/EO 模型沒看過）、Codex 的快取偵測結果 geom_val_raw.pkl、官方 TIoU（類別合併）。
用法：python geom_v2_val.py
"""
import json, os, pickle, sys
import numpy as np
import cv2
from shapely.geometry import Polygon

sys.path.insert(0, __import__("ext_path").ext("codex_src", r"D:\codextaiyang\src"))
import fg_refine as FR
from fg_refine import refine_image, foreground, _region_polygon
from tiou_metric import f1_single_class
from geom_fg_refine_val import poly_v2, load_gt, imread, THR, SRC

CACHE = __import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl")


def comps(mask, min_area):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [(lab == i) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]


def post(img, polys, refined, pad, thr=20, add=0.0, split=0.0):
    """refined：refine_image 的輸出（None = 丟掉）。add / split：補漏抓、拆黏連。"""
    out = [p for p in refined if p is not None]
    if not (add or split) or not out:
        return out
    h, w = img.shape[:2]
    fg = foreground(img, thr)
    areas = [Polygon(p).area for p in out]
    med = float(np.median(areas))
    if split:
        new = []
        for p in out:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(np.asarray(p, np.float32) * 4).astype(np.int32)], 1, shift=2)
            cs = comps(m.astype(bool) & fg, split * med)
            if len(cs) >= 2:
                for c in cs:
                    q = _region_polygon(c, pad=pad)
                    if q:
                        new.append(q)
            else:
                new.append(p)
        out = new
    if add:
        cov = np.zeros((h, w), np.uint8)
        for p in out:
            cv2.fillPoly(cov, [np.round(np.asarray(p, np.float32) * 4).astype(np.int32)], 1, shift=2)
        free = fg & ~cv2.dilate(cov, np.ones((5, 5), np.uint8)).astype(bool)
        for c in comps(free, add * med):
            q = _region_polygon(c, pad=pad)
            if q:
                out.append(q)
    return out


def evaluate(raw, mod, variant, pad, reach=0, add=0.0, split=0.0):
    pred, gt = {}, {}
    for (m, i), objs in raw.items():
        if m != mod:
            continue
        keep = [o for o in objs if o["conf"] >= THR[o["label"]]]
        polys = [p for p in (poly_v2(o["xy"], mod) for o in keep) if p is not None]
        if variant == "base":
            pred[i] = polys
        else:
            img = imread(os.path.join(SRC, "9_16_train_set", "train", mod, "image", i + ".jpg"))
            if variant == "clip":
                ref = refine_image(img, polys, None, mode="clip", thr=20, pad=pad, overlap="nearest")
            else:
                ref = refine_image(img, polys, None, mode="partition", reach=reach, thr=20, pad=pad, overlap="nearest")
            pred[i] = post(img, polys, ref, pad, add=add, split=split)
        gt[i] = load_gt(mod, i)
    f1, R, P, nP, nG = f1_single_class(pred, gt)
    return f1, R, P, nP, nG


def main():
    raw = pickle.load(open(CACHE, "rb"))
    runs = []
    for mod, pad in (("IR", 1.0), ("EO", 0.5)):
        runs += [(mod, "base", pad, 0, 0, 0), (mod, "clip", pad, 0, 0, 0)]
        runs += [(mod, "part", pad, r, 0, 0) for r in (2, 4, 8)]
        runs += [(mod, "clip", pad, 0, a, 0) for a in (0.3, 0.5)]
        runs += [(mod, "clip", pad, 0, 0, s) for s in (0.3, 0.5)]
        runs += [(mod, "clip", pad, 0, 0.5, 0.5)]
    res = []
    for mod, v, pad, r, a, s in runs:
        f1, R, P, nP, nG = evaluate(raw, mod, v, pad, r, a, s)
        res.append(dict(mod=mod, variant=v, pad=pad, reach=r, add=a, split=s, F1=f1, R=R, P=P, nP=nP, nG=nG))
        print("%-2s %-5s pad %.2f reach %d add %.1f split %.1f | F1 %.4f  R %.4f  P %.4f  n %d/%d" % (mod, v, pad, r, a, s, f1, R, P, nP, nG), flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "geom_v2_val.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
