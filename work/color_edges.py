# -*- coding: utf-8 -*-
"""彩色外框四邊偏差的直接量測（11/5）。
  - 基礎檔（裁切前）/ 現況，相對修正後遮罩邊界的四邊位置（外側邊）
  - 相鄰面板之間的間隙（內側邊）：彩色現況、彩色基礎檔 vs 訓練 GT 小面板。內側邊看不到遮罩，只能從左右鄰片的重疊 / 間隙判斷
用法：python color_edges.py
"""
import json, os, sys, glob, collections
import numpy as np
import cv2
from color_fgfix import color_keys, BASE, imread, ROOT, poly, HERE
from edge_bias import collect, stats
from offset_probe import TRAIN


def gaps(polys, axis_tol=3):
    """水平 / 垂直相鄰框的間隙（+ = 有縫、− = 重疊），只用接近軸向的四邊框。"""
    R = []
    for p in polys:
        q = np.asarray(p, np.float32)
        if len(q) < 4:
            continue
        (_, _), (w, h), a = cv2.minAreaRect(q)
        if min(abs(a), abs(a - 90), abs(a + 90)) > axis_tol:
            continue
        R.append((q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()))
    if len(R) < 2:
        return [], []
    R = np.array(R); gx, gy = [], []
    W = np.median(R[:, 1] - R[:, 0]); H = np.median(R[:, 3] - R[:, 2])
    for i in range(len(R)):
        for j in range(len(R)):
            if i == j:
                continue
            oy = min(R[i, 3], R[j, 3]) - max(R[i, 2], R[j, 2]); ox = min(R[i, 1], R[j, 1]) - max(R[i, 0], R[j, 0])
            d = R[j, 0] - R[i, 1]
            if oy > .7 * H and -.4 * W < d < .3 * W:
                gx.append(d)
            d = R[j, 2] - R[i, 3]
            if ox > .7 * W and -.4 * H < d < .3 * H:
                gy.append(d)
    return gx, gy


def show(name, G):
    gx = np.concatenate([g[0] for g in G if len(g[0])]); gy = np.concatenate([g[1] for g in G if len(g[1])])
    print("%-22s 左右間隙 中位 %+.2f（n=%d，四分位 %+.2f～%+.2f）｜上下間隙 中位 %+.2f（n=%d，四分位 %+.2f～%+.2f）" % (
        name, np.median(gx), len(gx), *np.percentile(gx, [25, 75]), np.median(gy), len(gy), *np.percentile(gy, [25, 75])))


def main():
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_regrid_all.json"), encoding="utf-8"))
    base = json.load(open(BASE, encoding="utf-8"))
    keys = color_keys(S)
    imgs = {k: imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))) for k in keys}
    stats(collect((imgs[k], [o["points"] for o in base[k]]) for k in keys), "彩色 基礎檔（裁切前）")
    stats(collect((imgs[k], [o["points"] for o in S[k]]) for k in keys), "彩色 現況")
    show("彩色 基礎檔（裁切前）", [gaps([o["points"] for o in base[k]]) for k in keys])
    show("彩色 現況", [gaps([o["points"] for o in S[k]]) for k in keys])
    G = []
    for f in sorted(glob.glob(os.path.join(TRAIN, "IR", "label", "*.json")))[::2]:
        P = [s["points"] for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) == 4]
        if P and np.median([min(cv2.minAreaRect(np.asarray(p, np.float32))[1]) for p in P]) < 45:
            G.append(gaps(P))
    show("訓練 GT（小面板）", G)
    A = json.load(open(os.path.join(ROOT, "FINAL_submission_ovfix.json"), encoding="utf-8"))
    F = json.load(open(os.path.join(ROOT, "FINAL_submission_regrid_all.json"), encoding="utf-8"))
    from build_fg_refined_submission import is_color, short_side
    dk = [k for k in sorted(A) if "/IR/" in k and A[k] and k not in set(keys) and short_side(A[k]) < 40]
    show("測試密集 修正前", [gaps([o["points"] for o in A[k]]) for k in dk])
    show("測試密集 修正後", [gaps([o["points"] for o in F[k]]) for k in dk])


if __name__ == "__main__":
    main()
