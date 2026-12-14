# -*- coding: utf-8 -*-
"""多視角熱點位置穩定度：真熱斑固定在面板上、反光會隨視角移動（Bommes et al. 2021 的物理原理）（10/27）。
對每一組跨畫面對應的面板（A 視角面板 i ↔ B 視角面板 j，單應性 H）：
  A 中熱點位置 pA = 面板內「相對溫度」最大處（3×3 平均）；用 H 投影到 B → qB
  B 中在 qB 附近（半徑 0.25 × 面板短邊）的相對溫度峰值 vs B 面板內最大值 → 保留率 keep = 附近峰值 / 全面板峰值
  B 中熱點位置 pB 與 qB 的距離 / 面板短邊 → dist
每片面板：對所有對應取 dist 中位數、keep 中位數（兩個方向都算）。
訓練集驗證：在各 fold 模型分數的前 3R 名面板中（= 模型覺得像 hotspot 的），dist / keep 區分真 hotspot vs 誤判的 AUC。
用法：python mv_stability.py train   /   python mv_stability.py test
"""
import csv, glob, json, os, sys
import numpy as np
import cv2

import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "9_16_train_set", "train", "IR")


def poly4(p):
    p = np.asarray(p, np.float32)
    return p if len(p) > 2 else np.array([[p[0][0], p[0][1]], [p[1][0], p[0][1]], [p[1][0], p[1][1]], [p[0][0], p[1][1]]], np.float32)


def rel_map(gray, poly):
    """面板內相對溫度圖（面板外為 −inf）與面板短邊。"""
    m = np.zeros(gray.shape, np.uint8); cv2.fillPoly(m, [np.round(poly4(poly)).astype(np.int32)], 1)
    g = cv2.blur(gray.astype(np.float32), (3, 3))
    v = g[m > 0]
    if v.size < 10:
        return None, 1.0
    z = np.where(m > 0, (g - np.median(v)) / (v.std() + 1e-3), -np.inf)
    return z, float(min(cv2.minAreaRect(poly4(poly))[1]))


def pair_stats(gA, gB, polyA, polyB, H):
    zA, sA = rel_map(gA, polyA); zB, sB = rel_map(gB, polyB)
    if zA is None or zB is None:
        return None
    yA, xA = np.unravel_index(np.argmax(zA), zA.shape)
    q = cv2.perspectiveTransform(np.float32([[[xA, yA]]]), H)[0, 0]
    yB, xB = np.unravel_index(np.argmax(zB), zB.shape)
    r = max(2, int(round(0.25 * sB)))
    qx, qy = int(round(q[0])), int(round(q[1]))
    win = zB[max(0, qy - r):qy + r + 1, max(0, qx - r):qx + r + 1]
    near = float(win.max()) if win.size and np.isfinite(win).any() else 0.0
    peak = float(zB.max())
    return np.hypot(xB - q[0], yB - q[1]) / max(sB, 1e-3), near / peak if peak > 0 else 0.0


def per_panel(pairs, shapes, read):
    """pairs：[(imgA, imgB, H(A→B), [(i, j)...])]。回傳 {(img, idx): (dist 中位數, keep 中位數)}。"""
    acc = {}
    cache = {}
    def g(k):
        if k not in cache:
            if len(cache) > 40:
                cache.clear()
            cache[k] = read(k)
        return cache[k]
    for a, b, H, corr in pairs:
        H = np.asarray(H, np.float64); Hi = np.linalg.inv(H)
        for i, j in corr:
            s1 = pair_stats(g(a), g(b), shapes[a][i], shapes[b][j], H)
            s2 = pair_stats(g(b), g(a), shapes[b][j], shapes[a][i], Hi)
            if s1:
                acc.setdefault((a, i), []).append(s1)
            if s2:
                acc.setdefault((b, j), []).append(s2)
    return {k: tuple(np.median(np.array(v), 0)) for k, v in acc.items()}


def run_train():
    import mv_train_check as T
    import gray_val as GV
    from hotspot_cls import auc
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    shapes = {}
    for f in sorted(glob.glob(os.path.join(SRC, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        shapes[i] = [s["points"] for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    GV.evaluate(T.BASE, verbose=False)
    X, y, ids_all, folds = GV._DATA["X"], GV._DATA["y"], GV._DATA["ids"], GV._DATA["folds"]
    offset, n = {}, 0
    for i in sorted(shapes):
        offset[i] = n; n += len(shapes[i])
    sift, bf = cv2.SIFT_create(nfeatures=3000), cv2.BFMatcher(cv2.NORM_L2)
    read = lambda k: cv2.imdecode(np.fromfile(os.path.join(SRC, "image", k + ".jpg"), np.uint8), 0)
    for k in GV.FOLDS:
        m = np.where(np.isin(ids_all, folds[k]))[0]
        s = GV.scores(T.BASE, k, X, np.isin(ids_all, folds[k]))
        R = int(y[m].sum())
        by_g = {}
        for i in sorted(set(ids_all[m])):
            by_g.setdefault(grp.get(i, "?"), []).append(i)
        pairs = []
        for g_, gi in by_g.items():
            sh = {i: [{"points": p} for p in shapes[i]] for i in gi}
            for ia, ib, corr in T.register(sorted(gi), sh, sift, bf):
                # 重算單應性（register 沒回傳 H）：用面板中心對應估計
                ca = np.float32([cv2.minAreaRect(poly4(shapes[ia][a]))[0] for a, _ in corr])
                cb = np.float32([cv2.minAreaRect(poly4(shapes[ib][b]))[0] for _, b in corr])
                Hm, _ = cv2.findHomography(ca, cb, cv2.RANSAC, 5.0)
                if Hm is not None:
                    pairs.append((ia, ib, Hm, corr))
        st = per_panel(pairs, shapes, read)
        top = np.argsort(-s)[:3 * R]
        rows = []
        for t in top:
            g_idx = int(m[t]); img = ids_all[g_idx]; local = g_idx - offset[img]
            if (img, local) in st:
                rows.append((int(y[g_idx]), *st[(img, local)]))
        rows = np.array(rows)
        if len(rows) == 0 or rows[:, 0].min() == rows[:, 0].max():
            print("fold %s：前 3R 名中有多視角的 %d 片，無法比較" % (k, len(rows))); continue
        print("fold %s：前 3R=%d 名中有多視角的 %d 片（真 %d / 誤判 %d）；位置漂移 dist 中位數 真 %.2f / 誤判 %.2f（AUC 低者為真 %.3f）；熱點保留 keep 中位數 真 %.2f / 誤判 %.2f（AUC %.3f）" % (
            k, 3 * R, len(rows), int(rows[:, 0].sum()), int((1 - rows[:, 0]).sum()),
            np.median(rows[rows[:, 0] == 1, 1]), np.median(rows[rows[:, 0] == 0, 1]), auc(rows[:, 0], -rows[:, 1]),
            np.median(rows[rows[:, 0] == 1, 2]), np.median(rows[rows[:, 0] == 0, 2]), auc(rows[:, 0], rows[:, 2])), flush=True)


def run_test():
    """彩色測試：每片面板的位置漂移（用 mv_pairs_color.json 的單應性），存 side 檔；比較已知真 / 已知假的漂移。"""
    sys.path.insert(0, __import__("ext_path").ext("codex_src", r"D:\codextaiyang\src"))
    from build_fg_refined_submission import imread
    from p790_quota import match
    from screen import _load
    from hotspot_cls import auc
    HERE = os.path.dirname(os.path.abspath(__file__))
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_col0.5t_gadq.json"), encoding="utf-8"))
    pairs = json.load(open(os.path.join(HERE, "mv_pairs_color.json")))
    shapes = {k: [o["points"] for o in v] for k, v in S.items() if "/IR/" in k}
    read = lambda k: cv2.cvtColor(imread(os.path.join(ROOT, "9_30_test_set", k.replace("/", os.sep))), cv2.COLOR_BGR2GRAY)
    st = per_panel([(p["a"], p["b"], p["H"], p["corr"]) for p in pairs], shapes, read)
    # 對應到 preds（已知真 / 已知假以 preds 的 (key, j) 表示）
    C = _load(); d = C["d"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    out = {}
    for k in {a for a, _ in st}:
        js = [j for j, o in enumerate(d[k]) if o.get("color")]
        ix = [i for i in range(len(S[k])) if S[k][i]["label"] in ("solar_panel", "hotspot")]
        for a, b in match([S[k][i] for i in ix], [sel[k][j]["points"] for j in js]).items():
            if (k, ix[a]) in st:
                out[(k, js[b])] = st[(k, ix[a])]
    json.dump({"field": "mv_dist", "values": [[k, j, round(float(v[0]), 4)] for (k, j), v in out.items()]},
              open(os.path.join(HERE, "side_mv_dist.json"), "w", encoding="utf-8"))
    lt = [out[x][0] for x in C["lt"] if x in out]; lf = [out[x][0] for x in C["lf"] if x in out]
    B = C["B"]
    sel_d = [out[x][0] for x in B if x in out]
    print("彩色面板有多視角漂移值 %d 片；已知真 %d 片 漂移中位數 %.3f｜已知假 %d 片 %.3f｜目前選的 hotspot %d 片 %.3f" % (
        len(out), len(lt), np.median(lt), len(lf), np.median(lf), len(sel_d), np.median(sel_d)))
    yy = np.r_[np.ones(len(lt)), np.zeros(len(lf))]; vv = np.r_[lt, lf]
    print("已知真 vs 已知假：漂移越小越像真的 AUC %.3f" % auc(yy, -vv))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        run_train()
    else:
        run_test()
