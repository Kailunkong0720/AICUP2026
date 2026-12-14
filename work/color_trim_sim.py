# -*- coding: utf-8 -*-
"""彩色 IR 外框：模擬彩色圖上比較「完整裁切」與「只裁不擴」的留邊（10/27）。
排行榜：彩色只裁不擴 0.5 → 0.8798597（hotspot +0.0021、solar +0.0009，新最高）；彩色完整裁切 1.0（連同近拍 1.0）→ 掉分。
模擬（Codex simulate_color_mask_shift.py 的做法，只讀沿用）：104 張灰階驗證圖用測試彩色調色盤上色、遮背景、
以彩色測試圖估計的 JPEG 品質（4:2:0）重新壓縮 → 在模擬彩色圖上做外框裁切，官方 TIoU（G02 / 近拍分開）。
用法：python color_trim_sim.py
"""
import csv, glob, os, pickle, sys
import numpy as np
sys.path.insert(0, __import__("ext_path").ext("codex_src", r"D:\codextaiyang\src"))
from simulate_color_mask_shift import palette_lut, encode, jpeg_quality, is_color, imread
from geom_fg_refine_val import poly_v2, THR, SRC, CACHE, load_gt
from fg_refine import refine_image
from tiou_metric import f1_single_class


def main():
    test = sorted(glob.glob(os.path.join(SRC, r"9_30_test_set\test\IR\image\*.jpg")))
    color_files = [f for f in test if is_color(imread(f))]
    qc = int(np.median([jpeg_quality(f) for f in color_files[:40]]))
    lut, (lo, hi) = palette_lut(color_files)
    ids = open(os.path.join(SRC, "work", "val_ids.txt")).read().split()
    raw = pickle.load(open(CACHE, "rb"))
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(SRC, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    sim, polys = {}, {}
    for i in ids:
        g = imread(os.path.join(SRC, r"9_16_train_set\train\IR\image", i + ".jpg"))[..., 0].astype(np.float32)
        M = g > 20
        a, b = np.percentile(g[M], [1, 99.5]) if M.sum() > 100 else (0, 255)
        col = lut[np.clip((g - a) / (b - a + 1e-6) * (hi - lo) + lo, 0, 255).astype(np.uint8)]
        col[~M] = 0
        sim[i] = encode(col, qc, 2)
        polys[i] = [p for p in (poly_v2(o["xy"], "IR") for o in raw[("IR", i)] if o["conf"] >= THR[o["label"]]) if p]
    gt = {i: load_gt("IR", i) for i in ids}
    sets = {"G02": [i for i in ids if grp.get(i) == "G02"], "近拍": [i for i in ids if grp.get(i) != "G02"], "全部": ids}
    print("JPEG 品質 %d；%s" % (qc, {k: len(v) for k, v in sets.items()}))
    runs = [("不動", None, False)] + [("完整裁切", p, False) for p in (0.25, 0.5, 0.75, 1.0)] + \
           [("只裁不擴", p, True) for p in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)]
    for name, pad, trim in runs:
        if pad is None:
            pred = polys
        else:
            pred = {i: [p for p in refine_image(sim[i], polys[i], None, thr=20, mode="clip", overlap="nearest", pad=pad, trim_only=trim) if p is not None] for i in ids}
        row = ["%s %.4f" % (k, f1_single_class({i: pred[i] for i in v}, {i: gt[i] for i in v})[0]) for k, v in sets.items()]
        print("%-6s 留邊 %-4s %s" % (name, "" if pad is None else pad, "  ".join(row)), flush=True)


if __name__ == "__main__":
    main()
