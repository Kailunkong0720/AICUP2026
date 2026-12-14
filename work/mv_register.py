# -*- coding: utf-8 -*-
"""多視角：彩色測試圖之間的幾何對齊（10/27）。
Codex 發現 61.6% 測試切圖在別張測試圖有近乎相同的切圖 → 無人機連拍畫面重疊，同一片實體面板出現在多張圖。
這裡用幾何方式對齊：SIFT（亮度圖）+ ratio test + RANSAC 單應性；候選配對 = 縮圖相似度前 8 名。
有效對齊（內點 ≥ 25 且內點比例 ≥ 0.3）後，把 A 圖每片面板中心經單應性投到 B 圖，找最近的面板中心（< 0.35 × 面板短邊）= 對應。
輸出：mv_pairs.json（配對、單應性、面板對應），並印出重疊程度與「目前選片在對應面板間是否一致」。
用法：python mv_register.py [kind=color|gray_dense|gray_close] [sub=<提交檔>]
"""
import json, os, sys
import numpy as np
import cv2
sys.path.insert(0, __import__("ext_path").ext("codex_src", r"D:\codextaiyang\src"))
from build_fg_refined_submission import imread, is_color, short_side

import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "FINAL_submission_fg_col0.5t_gadq.json")


def centers(objs):
    C, S = [], []
    for o in objs:
        p = np.asarray(o["points"], np.float32)
        if len(p) < 3:
            p = np.array([[p[0][0], p[0][1]], [p[1][0], p[0][1]], [p[1][0], p[1][1]], [p[0][0], p[1][1]]], np.float32)
        (cx, cy), (w, h), _ = cv2.minAreaRect(p)
        C.append((cx, cy)); S.append(min(w, h))
    return np.array(C, np.float32), np.array(S, np.float32)


def main(kind="color", sub=SUB):
    S = json.load(open(sub, encoding="utf-8"))
    keys = []
    for k, v in S.items():
        if "/IR/" not in k:
            continue
        img = imread(os.path.join(ROOT, "9_30_test_set", k.replace("/", os.sep)))
        kd = "color" if is_color(img) else ("gray_dense" if short_side(v) < 40 else "gray_close")
        if kd == kind:
            keys.append(k)
    sift = cv2.SIFT_create(nfeatures=3000)
    feats, thumbs, imgs = {}, {}, {}
    for k in keys:
        im = imread(os.path.join(ROOT, "9_30_test_set", k.replace("/", os.sep)))
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        imgs[k] = g
        feats[k] = sift.detectAndCompute(g, (g > 20).astype(np.uint8) * 255)
        t = cv2.resize(g, (64, 51), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        thumbs[k] = (t - t.mean()) / (t.std() + 1e-6)
    T = np.stack([thumbs[k] for k in keys]); sim = T @ T.T / T.shape[1]
    np.fill_diagonal(sim, -9)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pairs = []
    for a in range(len(keys)):
        for b in np.argsort(-sim[a])[:8]:
            if b <= a and a in [x for x in np.argsort(-sim[b])[:8]]:
                continue
            ka, kb = keys[a], keys[b]
            (pa, da), (pb, db) = feats[ka], feats[kb]
            if da is None or db is None or len(pa) < 30 or len(pb) < 30:
                continue
            m = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
            if len(m) < 25:
                continue
            A = np.float32([pa[x.queryIdx].pt for x in m]); B = np.float32([pb[x.trainIdx].pt for x in m])
            H, inl = cv2.findHomography(A, B, cv2.RANSAC, 3.0)
            if H is None or inl.sum() < 25 or inl.mean() < 0.3:
                continue
            ca, sa = centers(S[ka]); cb, sb = centers(S[kb])
            proj = cv2.perspectiveTransform(ca.reshape(-1, 1, 2), H).reshape(-1, 2)
            d = np.linalg.norm(proj[:, None] - cb[None], axis=2)
            j = d.argmin(1); ok = d[np.arange(len(j)), j] < 0.35 * np.median(sb)
            corr = [(int(i), int(j[i])) for i in np.where(ok)[0]]
            if len(corr) < 5:
                continue
            pairs.append({"a": ka, "b": kb, "inliers": int(inl.sum()), "ratio": float(inl.mean()), "H": H.tolist(), "corr": corr})
    json.dump(pairs, open(os.path.join(ROOT, "work", "mv_pairs_%s.json" % kind), "w"))
    # 統計
    linked = set()
    n_pan = sum(len(S[k]) for k in keys)
    inconsistent, both, one = 0, 0, 0
    for p in pairs:
        for i, j in p["corr"]:
            linked.add((p["a"], i)); linked.add((p["b"], j))
            ha, hb = S[p["a"]][i]["label"] == "hotspot", S[p["b"]][j]["label"] == "hotspot"
            both += ha and hb; one += ha != hb
    imgs_linked = {p["a"] for p in pairs} | {p["b"] for p in pairs}
    print("%s：%d 張圖、%d 片面板；有效對齊配對 %d 組（涉及 %d 張圖）；有跨畫面對應的面板 %d 片（%.0f%%）" % (
        kind, len(keys), n_pan, len(pairs), len(imgs_linked), len(linked), 100 * len(linked) / max(n_pan, 1)))
    print("對應面板對中：兩邊都是 hotspot %d 對、只有一邊是 hotspot %d 對（不一致比例 %.0f%%）" % (both, one, 100 * one / max(both + one, 1)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("kind", "color"), o.get("sub", SUB))
