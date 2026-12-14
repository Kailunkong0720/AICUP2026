# -*- coding: utf-8 -*-
"""測試圖 ↔ 訓練圖的整張幾何對齊（10/29，新方向：把訓練集人工標註直接搬到測試面板）。

假設：若主辦單位按「畫面」而非「場地」切分，很多測試畫面和訓練畫面拍的是同一批實體面板（連拍相隔幾秒）。
做法：IR 影像（彩色先用 ir_color.normalize_ir 轉灰階）縮圖相關係數找每張測試圖最像的 K 張訓練圖 → SIFT + ratio test +
RANSAC 單應性（內點 ≥ 30、比例 ≥ 0.3）。成功的配對存 cross_pairs.json：[test_key, train_id, 內點, 比例, H(測試→訓練)]。
用法：python cross_register.py [K=6]
"""
import json, os, sys, glob
import numpy as np
import cv2
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    col = np.abs(img[::4, ::4, 0].astype(int) - img[::4, ::4, 1]).mean() + np.abs(img[::4, ::4, 1].astype(int) - img[::4, ::4, 2]).mean() > 6
    g = cv2.cvtColor(normalize_ir(img) if col else img, cv2.COLOR_BGR2GRAY)
    return g, col


def thumb(g):
    t = cv2.resize(g, (64, 51), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (t - t.mean()) / (t.std() + 1e-6)


def main(K):
    sift, bf = cv2.SIFT_create(nfeatures=3000), cv2.BFMatcher(cv2.NORM_L2)
    tr = sorted(glob.glob(os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", "*.jpg")))
    te = sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", "IR", "image", "*.jpg")))
    TR = {}
    for f in tr:
        g, _ = load(f)
        TR[os.path.basename(f)[:-4]] = (thumb(g), sift.detectAndCompute(g, (g > 20).astype(np.uint8) * 255))
    tids = sorted(TR); TT = np.stack([TR[i][0] for i in tids])
    out, stats = [], {"color": [0, 0], "gray": [0, 0]}
    for n, f in enumerate(te):
        key = "test/IR/image/" + os.path.basename(f)
        g, col = load(f)
        th = thumb(g); sim = TT @ th / len(th)
        pa, da = sift.detectAndCompute(g, (g > 20).astype(np.uint8) * 255)
        best = None
        if da is not None and len(pa) >= 30:
            for b in np.argsort(-sim)[:K]:
                pb, db = TR[tids[b]][1]
                if db is None or len(pb) < 30:
                    continue
                m = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
                if len(m) < 30:
                    continue
                A = np.float32([pa[x.queryIdx].pt for x in m]); B = np.float32([pb[x.trainIdx].pt for x in m])
                Hm, inl = cv2.findHomography(A, B, cv2.RANSAC, 3.0)
                if Hm is None or inl.sum() < 30 or inl.mean() < 0.3:
                    continue
                if best is None or inl.sum() > best[2]:
                    best = (key, tids[b], int(inl.sum()), round(float(inl.mean()), 3), Hm.tolist(), round(float(sim[b]), 3))
        grp = "color" if col else "gray"
        stats[grp][1] += 1
        if best:
            out.append(best); stats[grp][0] += 1
        if n % 100 == 0:
            print("  %d / %d" % (n, len(te)), flush=True)
    json.dump(out, open(os.path.join(HERE, "cross_pairs.json"), "w"))
    print("對齊成功：彩色 %d / %d、灰階 %d / %d" % (stats["color"][0], stats["color"][1], stats["gray"][0], stats["gray"][1]))
    print("內點分布：", np.percentile([o[2] for o in out], [10, 50, 90]).round().tolist() if out else "-")


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("K", 6)))
