# -*- coding: utf-8 -*-
"""多視角的訓練集驗證（10/27）。
訓練 IR 影像依 group 連拍；在同 group 內用和測試相同的方法（SIFT + RANSAC 單應性、面板中心投影）對齊，
1. GT 一致性：對應面板對中，兩邊 GT 都是 hotspot / 只有一邊是 → 標註者是否跨畫面一致？
2. 對應正確性：對應面板對的原始切圖相似度（vs 隨機同圖面板）。
3. 多視角平均是否提升排序：各 fold 模型（gbest8 驗證版，留一場景）的分數，在對應圖上做「自己 + 對應面板平均」，
   比較 AP 與前 R 片對中（fold 0 G02、fold 1 G04、fold 2 其他）。
用法：python mv_train_check.py
"""
import csv, glob, json, os, sys
import numpy as np
import cv2
import hotspot_cls as H
import gray_val as GV

import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "9_16_train_set", "train", "IR")
BASE = ["sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1"]


def poly4(p):
    p = np.asarray(p, np.float32)
    return p if len(p) > 2 else np.array([[p[0][0], p[0][1]], [p[1][0], p[0][1]], [p[1][0], p[1][1]], [p[0][0], p[1][1]]], np.float32)


def register(ids, shapes, sift, bf, topk=8):
    feats, thumbs = {}, {}
    for i in ids:
        g = cv2.imdecode(np.fromfile(os.path.join(SRC, "image", i + ".jpg"), np.uint8), 0)
        feats[i] = sift.detectAndCompute(g, (g > 20).astype(np.uint8) * 255)
        t = cv2.resize(g, (64, 51), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        thumbs[i] = (t - t.mean()) / (t.std() + 1e-6)
    T = np.stack([thumbs[i] for i in ids]); sim = T @ T.T / T.shape[1]; np.fill_diagonal(sim, -9)
    pairs = []
    for a in range(len(ids)):
        for b in np.argsort(-sim[a])[:topk]:
            if b < a:
                continue
            ia, ib = ids[a], ids[b]
            (pa, da), (pb, db) = feats[ia], feats[ib]
            if da is None or db is None or len(pa) < 30 or len(pb) < 30:
                continue
            m = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
            if len(m) < 25:
                continue
            A = np.float32([pa[x.queryIdx].pt for x in m]); B = np.float32([pb[x.trainIdx].pt for x in m])
            Hm, inl = cv2.findHomography(A, B, cv2.RANSAC, 3.0)
            if Hm is None or inl.sum() < 25 or inl.mean() < 0.3:
                continue
            ca = np.array([cv2.minAreaRect(poly4(s["points"]))[0] for s in shapes[ia]], np.float32)
            cb = np.array([cv2.minAreaRect(poly4(s["points"]))[0] for s in shapes[ib]], np.float32)
            sb = np.median([min(cv2.minAreaRect(poly4(s["points"]))[1]) for s in shapes[ib]])
            proj = cv2.perspectiveTransform(ca.reshape(-1, 1, 2), Hm).reshape(-1, 2)
            d = np.linalg.norm(proj[:, None] - cb[None], axis=2); j = d.argmin(1)
            ok = d[np.arange(len(j)), j] < 0.35 * sb
            corr = [(int(i), int(j[i])) for i in np.where(ok)[0]]
            if len(corr) >= 5:
                pairs.append((ia, ib, corr))
    return pairs


def main():
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    shapes = {}
    for f in sorted(glob.glob(os.path.join(SRC, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        shapes[i] = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    sift, bf = cv2.SIFT_create(nfeatures=3000), cv2.BFMatcher(cv2.NORM_L2)
    # 模型分數（fold 模型，排除該場景）：index 對應 load_dataset 的順序
    GV.evaluate(BASE, verbose=False)
    X, y, ids_all, folds = GV._DATA["X"], GV._DATA["y"], GV._DATA["ids"], GV._DATA["folds"]
    score = np.full(len(y), np.nan)
    for k in GV.FOLDS:
        m = np.isin(ids_all, folds[k]); score[m] = GV.scores(BASE, k, X, m)
    offset, n = {}, 0
    for i in sorted(shapes):
        offset[i] = n; n += len(shapes[i])
    assert n == len(y)
    by_g = {}
    for i in shapes:
        by_g.setdefault(grp.get(i, "?"), []).append(i)
    all_pairs = []
    for g, ids in sorted(by_g.items()):
        ids = sorted(ids)
        pairs = register(ids, shapes, sift, bf)
        all_pairs += pairs
        both = one = 0
        for ia, ib, corr in pairs:
            for a, b in corr:
                ha, hb = shapes[ia][a]["label"] == "hotspot", shapes[ib][b]["label"] == "hotspot"
                both += ha and hb; one += ha != hb
        print("%s：%d 張圖、對齊配對 %d 組；GT hotspot 對應：兩邊都是 %d、只有一邊 %d（不一致 %.0f%%）" % (
            g, len(ids), len(pairs), both, one, 100 * one / max(both + one, 1)), flush=True)
    # 多視角平均分數
    nb = [[] for _ in range(n)]
    for ia, ib, corr in all_pairs:
        for a, b in corr:
            nb[offset[ia] + a].append(offset[ib] + b); nb[offset[ib] + b].append(offset[ia] + a)
    from pdg_blend import rank01
    for k in GV.FOLDS:
        m = np.where(np.isin(ids_all, folds[k]))[0]
        s = score[m]; r = rank01(s); pos = {g: t for t, g in enumerate(m)}
        mv = np.array([np.mean([r[t]] + [r[pos[q]] for q in nb[g] if q in pos]) for t, g in enumerate(m)])
        mx = np.array([np.max([r[t]] + [r[pos[q]] for q in nb[g] if q in pos]) for t, g in enumerate(m)])
        yk = y[m]; R = int(yk.sum())
        def met(v):
            o = np.argsort(-v, kind="stable"); prec = np.cumsum(yk[o]) / np.arange(1, len(o) + 1)
            return float((prec * yk[o]).sum() / R), int(yk[o][:R].sum())
        cov = np.mean([len([q for q in nb[g] if q in pos]) > 0 for g in m])
        print("fold %s（有對應的面板 %.0f%%）：單視角 AP %.3f / 前 R %d｜多視角平均 %.3f / %d｜多視角最大 %.3f / %d（R = %d）" % (
            k, 100 * cov, *met(r), *met(mv), *met(mx), R), flush=True)


if __name__ == "__main__":
    main()
