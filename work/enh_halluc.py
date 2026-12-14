# -*- coding: utf-8 -*-
"""增強方法的「假熱點檢查」（10/24，超解析度分身建議的 E0；不訓練、只用 CPU）。

取近拍場景（fold 1，G04）的正常面板，在面板內隨機位置植入小高斯熱點（σ 0.7～1.5 px、振幅 0.5～2 × 面板內標準差），
以 JPEG 品質 90 重新壓縮（模擬測試圖），再做各種增強（同 enh_exp.py），量兩件事：
  保留率 = 增強後植入點的峰值 z（相對面板中位數 / 標準差）÷ 增強前
  假峰比例 = 沒植入的正常面板中，增強後出現 z > 4 局部峰的比例 − 增強前
用法：python enh_halluc.py
"""
import json, glob, os, random
import cv2
import numpy as np
import hotspot_cls as H
from enh_exp import enhance

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ("base", "unsharp", "clahe", "nlm", "lanczos")


def panel_z(g, poly, at=None):
    m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [np.asarray(poly, np.int32)], 1)
    v = g[m > 0].astype(np.float64); med, sd = np.median(v), v.std() + 1e-6
    if at is not None:
        x, y = at
        win = g[max(0, y - 2):y + 3, max(0, x - 2):x + 3].astype(np.float64)
        return (win.max() - med) / sd
    return (v.max() - med) / sd


def main(n_img=40, seed=0):
    rng = random.Random(seed)
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    files = [f for f in sorted(glob.glob(os.path.join(H.SRC, "label", "*.json"))) if os.path.splitext(os.path.basename(f))[0] in set(folds["1"])]
    rng.shuffle(files)
    keep = {k: [] for k in KINDS}; fake = {k: [] for k in KINDS}
    for f in files[:n_img]:
        i = os.path.splitext(os.path.basename(f))[0]
        shapes = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3 and s["label"] == "solar_panel"]
        if len(shapes) < 2:
            continue
        g0 = H.read_gray(os.path.join(H.SRC, "image", i + ".jpg")).astype(np.float64)
        tgt = shapes[0]["points"]; ctrl = shapes[1]["points"]
        P = np.asarray(tgt, np.float64); c = P.mean(0)
        x, y = (c + (P[rng.randrange(len(P))] - c) * rng.uniform(0.2, 0.6)).astype(int)
        m = np.zeros(g0.shape, np.uint8); cv2.fillPoly(m, [P.astype(np.int32)], 1)
        sd = g0[m > 0].std()
        s = rng.uniform(0.7, 1.5); amp = rng.uniform(0.5, 2.0) * sd
        yy, xx = np.mgrid[:g0.shape[0], :g0.shape[1]]
        g1 = np.clip(g0 + amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s)), 0, 255).astype(np.uint8)
        g1 = cv2.imdecode(cv2.imencode(".jpg", g1, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 0)
        g0j = cv2.imdecode(cv2.imencode(".jpg", g0.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 0)
        # 植入熱點的對比 = 同一位置「有植入」減「沒植入」的 z 值（排除該處原本就亮的影響）
        base_c = panel_z(g1, tgt, (x, y)) - panel_z(g0j, tgt, (x, y)); base_fake = panel_z(g0j, ctrl) > 4
        if base_c < 0.3:
            continue
        for k in KINDS:
            e1, sc = enhance(g1, k); e0, _ = enhance(g0j, k)
            t = (np.asarray(tgt) * sc).tolist(); cc = (np.asarray(ctrl) * sc).tolist()
            at = (int(x * sc), int(y * sc))
            keep[k].append((panel_z(e1, t, at) - panel_z(e0, t, at)) / base_c)
            fake[k].append(float(panel_z(e0, cc) > 4) - float(base_fake))
    print("%-8s %16s %16s" % ("增強", "熱點峰值保留率", "假峰增加比例"))
    for k in KINDS:
        print("%-8s %10.2f±%.2f %14.2f" % (k, np.mean(keep[k]), np.std(keep[k]), np.mean(fake[k])))


if __name__ == "__main__":
    main()
