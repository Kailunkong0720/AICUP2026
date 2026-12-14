# -*- coding: utf-8 -*-
"""灰階密集圖 hotspot 重新挑選的離線分析（10/24，辯論共識第一優先）。

灰階密集測試圖（≥ 60 片面板，75 張、59 個 hotspot）很可能只在 Private 評分；最接近的有標註代理是遠拍 G02（fold 0）。
1. G02（fold 0 模型沒看過）：現行灰階組（gbest8 驗證版 4 模型）、外擴 30% 模型（m30 ×2）、混合（2/3 + 1/3）分數
   → isotonic 校準成 P(hotspot)；並算「峰值 − 周圍 8 片中位數」特徵（nb）在每張圖內排第一的比例。
2. 測試密集圖：目前選的 hotspot、緊鄰的兩片（中心距離 < 2.2 × 面板短邊）、每片的校準機率與 nb；
   未選但校準機率 ≥ 0.5 的候選。
用法：python dense_calib.py
"""
import json, os, glob
import numpy as np
import cv2
from sklearn.isotonic import IsotonicRegression
import hotspot_cls as H
import gray_val as GV

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = ["sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1"]
M30 = ["sw_m30lr1aug_s0", "sw_m30lr1aug_s1"]


def panel_stats(gray, polys):
    """每片面板：峰值（3×3 平均後最大）、中位數、中心、短邊長。"""
    gb = cv2.blur(gray.astype(np.float32), (3, 3))
    out = []
    for p in polys:
        m = np.zeros(gray.shape, np.uint8); cv2.fillPoly(m, [np.asarray(p, np.int32)], 1)
        v = gray[m > 0].astype(np.float32)
        if v.size < 5:
            out.append((0.0, 0.0, np.asarray(p, np.float32).mean(0), 1.0)); continue
        (cx, cy), (w, h), _ = cv2.minAreaRect(np.asarray(p, np.float32))
        out.append((float(gb[m > 0].max()), float(np.median(v)), np.array([cx, cy]), float(min(w, h))))
    return out


def nb_score(stats):
    """峰值 − 周圍 8 片面板中位數的中位數，除以圖內面板中位數的穩健標準差。"""
    C = np.array([s[2] for s in stats]); med = np.array([s[1] for s in stats]); pk = np.array([s[0] for s in stats])
    sig = 1.4826 * np.median(np.abs(med - np.median(med))) + 1e-3
    out = np.zeros(len(stats))
    for i in range(len(stats)):
        d = np.linalg.norm(C - C[i], axis=1); d[i] = np.inf
        nn = np.argsort(d)[:8]
        out[i] = (pk[i] - np.median(med[nn])) / sig
    return out


def main():
    GV.evaluate(BASE, verbose=False)
    X, y, ids, folds = GV._DATA["X"], GV._DATA["y"], GV._DATA["ids"], GV._DATA["folds"]
    m = np.isin(ids, folds["0"])
    sb, sm = GV.scores(BASE, "0", X, m), GV.scores(M30, "0", X, m)
    sx = 2 / 3 * sb + 1 / 3 * sm
    yk, ik = y[m], ids[m]
    # G02 的 nb 特徵（label 檔順序與 load_dataset 相同）
    nb = []
    for i in sorted(set(ik)):
        d = json.load(open(os.path.join(H.SRC, "label", i + ".json"), encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        nb += list(nb_score(panel_stats(H.read_gray(os.path.join(H.SRC, "image", i + ".jpg")), [s["points"] for s in shapes])))
    nb = np.array(nb)
    order_ids = sorted(set(ik))
    assert len(nb) == len(yk)
    first = {"nb": 0, "gb": 0, "mix": 0}; nimg = 0
    for i in order_ids:
        idx = np.where(ik == i)[0]
        if yk[idx].sum() == 0:
            continue
        nimg += 1
        for name, s in (("nb", nb), ("gb", sb), ("mix", sx)):
            first[name] += int(yk[idx][np.argmax(s[idx])] == 1)
    print("G02：有 hotspot 的圖 %d 張；圖內排第一就是真 hotspot：nb %d、現行 %d、混合 %d" % (nimg, first["nb"], first["gb"], first["mix"]))
    print("G02：每張圖 hotspot 數分布 %s" % np.bincount([int(yk[ik == i].sum()) for i in order_ids]))
    cal = {}
    for name, s in (("gb", sb), ("mix", sx)):
        cal[name] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, yk)
        for t in (0.1, 0.2, 0.3, 0.5, 0.8):
            print("  %s 分數 %.1f → 校準 P %.2f" % (name, t, cal[name].predict([t])[0]))
    # 測試密集圖
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    pairs, adds, kept = [], [], []
    for k, v in d.items():
        if "/IR/" not in k or any(o.get("color") for o in v):
            continue
        js = [j for j, o in enumerate(v) if "hot" in o]
        if len(js) < 60:
            continue
        g = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        st = panel_stats(g, [v[j]["points"] for j in js]); nbs = nb_score(st)
        gb = np.array([v[j]["hot_gbest8"] for j in js]); mx = 2 / 3 * gb + 1 / 3 * np.array([v[j]["hot_m30_4"] for j in js])
        pg, pm = cal["gb"].predict(gb), cal["mix"].predict(mx)
        chosen = [n for n, j in enumerate(js) if sel[k][j].get("hot") == 1.0]
        for n in chosen:
            kept.append((pg[n], pm[n], nbs[n]))
        if len(chosen) == 2:
            a, b = chosen
            dist = np.linalg.norm(st[a][2] - st[b][2]) / max(1.0, np.median([s[3] for s in st]))
            weak = a if pm[a] < pm[b] else b
            pairs.append((k.split("/")[-1], round(dist, 2), round(pm[a], 2), round(pm[b], 2), round(nbs[a], 1), round(nbs[b], 1), round(pm[weak], 2)))
        rank_nb = np.argsort(-nbs)
        for n in range(len(js)):
            if n not in chosen and pm[n] >= 0.5:
                adds.append((k.split("/")[-1], js[n], round(pm[n], 2), round(nbs[n], 1), int(np.where(rank_nb == n)[0][0]) + 1))
    kept = np.array(kept)
    print("\n測試密集圖：目前選 %d 片；校準 P（混合）中位數 %.2f、< 0.33 的 %d 片；nb 中位數 %.1f" % (
        len(kept), np.median(kept[:, 1]), (kept[:, 1] < 0.33).sum(), np.median(kept[:, 2])))
    adj = [p for p in pairs if p[1] < 2.2]
    print("選 2 片的圖 %d 張，其中緊鄰（中心距 < 2.2 × 面板短邊）%d 張；緊鄰對中較弱者的校準 P：%s" % (
        len(pairs), len(adj), sorted(p[6] for p in adj)))
    print("緊鄰對（圖、距離、P1、P2、nb1、nb2）：", adj[:12])
    print("未選但校準 P ≥ 0.5 的候選 %d 片：%s" % (len(adds), sorted(adds, key=lambda a: -a[2])[:20]))


if __name__ == "__main__":
    main()
