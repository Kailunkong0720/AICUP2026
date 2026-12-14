# -*- coding: utf-8 -*-
"""[fork-3] 12/02：完整方框的第二種偵測（樣板正規化互相關 NCC，和 fork3_sq2.py 的邊線規則獨立）。
NCC（cv2.TM_CCOEFF_NORMED）本身不受亮度 / 對比影響 → 適合暗色、低對比面板上的方框；把樣板縮放 0.55–1.7 倍找小 / 大方框；
另做「中心挖暗」樣板找框內有黑點的方框。
樣板：已知方框（sq_cnn_hits_r2_f.json，每片面板取一個命中點）的 24×24 灰階裁切，各自 z 分數正規化後平均。
偵測：每個尺度 NCC ≥ thr 的局部最大（7×7）；排除已有方框（r2_f、t8）中心 6 px 內、中心 4 px 內暗縫（灰階 < 40）、不在彩色面板內者。
分類：N1 尺度 ≤ 0.7 或 ≥ 1.3（小 / 大）；N2 一般尺度但低對比（裁切標準差 < 已知方框的 25 百分位）；N3 中心暗樣板；N0 其他。
用法：python fork3_sq2_ncc.py scan [thr=0.75]；python fork3_sq2_ncc.py sheet cls=N1 [n=48]；stats / build 同 fork3_sq2.py
"""
import collections, hashlib, json, os, random, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SCR = r"C:\Users\admin\AppData\Local\Temp\claude\88a38d2c849132b2\7ea15a75-ed38-446f-a3c0-79c6363d476b\scratchpad"
OUT = os.path.join(HERE, "fork3_sq2_ncc_hits.json")
SCALES = [0.55, 0.65, 0.8, 1.0, 1.3, 1.5, 1.7]


def gray(k):
    im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
    return im, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)


def template():
    import color_base, sq_cnn_add
    d, keys, sel, by = color_base.load()
    H = json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json")))
    crops, stds, seen = [], [], set()
    for k, hs in H.items():
        if not hs:
            continue
        im, G = gray(k); polys = {j: np.asarray(sel[k][j]["points"], np.float32) for j in by[k]}
        for cx, cy, p in hs:
            j = max(polys, key=lambda j: cv2.pointPolygonTest(polys[j], (float(cx), float(cy)), True))
            if (k, j) in seen or not (12 <= cx < G.shape[1] - 12 and 12 <= cy < G.shape[0] - 12):
                continue
            seen.add((k, j)); c = G[cy - 12:cy + 12, cx - 12:cx + 12]
            stds.append(float(c.std())); crops.append((c - c.mean()) / (c.std() + 1e-6))
    T = np.mean(crops, 0).astype(np.float32)
    Td = T.copy(); Td[10:14, 10:14] = T.min()          # 中心挖暗（黑點 / 符號）
    return T, Td, float(np.percentile(stds, 25)), len(crops)


def scan(thr):
    import color_base
    d, keys, sel, by = color_base.load()
    T, Td, std25, n = template()
    cv2.imwrite(os.path.join(SCR, "sq2_ncc_template.png"), cv2.resize(cv2.normalize(T, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), (192, 192), interpolation=cv2.INTER_NEAREST))
    E1 = json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))); E2 = json.load(open(os.path.join(HERE, "sq_marker_hits_f2_t8.json")))
    yy, xx = np.mgrid[-4:5, -4:5]; disk = (yy ** 2 + xx ** 2) <= 16
    hits = {}; n_ex = n_seam = 0
    print("樣板：已知方框 %d 片；已知方框裁切標準差 25 百分位 %.1f" % (n, std25))
    for k in sorted(by):
        im, G = gray(k); Hh, W = G.shape
        best = np.full((Hh, W), -1.0, np.float32); tag = np.zeros((Hh, W, 2), np.float32)
        for name, TT in (("n", T), ("d", Td)):
            for sc in (SCALES if name == "n" else [1.0]):
                t = cv2.resize(TT, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                r = cv2.matchTemplate(G, t, cv2.TM_CCOEFF_NORMED); h, w = t.shape
                full = np.full((Hh, W), -1.0, np.float32); full[h // 2:h // 2 + r.shape[0], w // 2:w // 2 + r.shape[1]] = r
                upd = full > best; best = np.where(upd, full, best)
                tag[upd] = [sc, 1.0 if name == "d" else 0.0]
        mx = cv2.dilate(best, np.ones((7, 7), np.uint8))
        Y, X = np.where((best == mx) & (best >= thr))
        polys = {j: np.asarray(sel[k][j]["points"], np.float32) for j in by[k]}
        gp = cv2.copyMakeBorder(G, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        res = []
        for y, x in zip(Y, X):
            if any(np.hypot(x - q[0], y - q[1]) <= 6 for q in E1.get(k, [])) or any(np.hypot(x - q[0], y - q[1]) <= 6 for q in E2.get(k, [])):
                n_ex += 1; continue
            if (gp[y + 4:y + 13, x + 4:x + 13][disk] < 40).any():
                n_seam += 1; continue
            js = [j for j, P in polys.items() if cv2.pointPolygonTest(P, (float(x), float(y)), False) >= 0]
            if not js:
                continue
            sc, dk = tag[y, x]; c = G[max(0, y - 12):y + 12, max(0, x - 12):x + 12]
            cls = "N3" if dk else ("N1" if sc <= 0.7 or sc >= 1.3 else ("N2" if c.std() < std25 else "N0"))
            res.append([int(x), int(y), float(sc), round(float(best[y, x]), 3), round(float(c.std()), 1), js[0], cls])
        hits[k] = res
    json.dump(hits, open(OUT, "w"))
    allh = [h for v in hits.values() for h in v]
    print("NCC ≥ %.2f 新候選 %d（%d 張圖）；排除已有方框 %d、暗縫 %d；分類 %s" % (
        thr, len(allh), sum(1 for v in hits.values() if v), n_ex, n_seam, dict(collections.Counter(h[6] for h in allh))))


def load(cls=None, nmin=0.0):
    H = json.load(open(OUT))
    return [(k, h) for k, v in H.items() for h in v if (cls is None or h[6] in cls) and h[3] >= nmin]


def sheet(cls, n, seed, nmin):
    items = load(cls, nmin); random.Random(seed).shuffle(items); items = items[:n]
    tiles = []
    for k, h in items:
        im, G = gray(k); cx, cy, R = h[0], h[1], 16; t = np.zeros((2 * R, 2 * R, 3), np.uint8)
        y0, x0 = max(0, cy - R), max(0, cx - R); c = im[y0:cy + R, x0:cx + R]
        t[y0 - (cy - R):y0 - (cy - R) + c.shape[0], x0 - (cx - R):x0 - (cx - R) + c.shape[1]] = c
        t = cv2.resize(t, (128, 128), interpolation=cv2.INTER_NEAREST)
        cv2.putText(t, "x%.2f %.2f sd%.0f" % (h[2], h[3], h[4]), (2, 124), 0, 0.35, (0, 255, 0), 1); tiles.append(t)
    while len(tiles) % 8:
        tiles.append(np.zeros((128, 128, 3), np.uint8))
    g = np.concatenate([np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles), 8)], 0)
    p = os.path.join(SCR, "sq2ncc_%s_s%d.jpg" % ("".join(cls), seed)); cv2.imwrite(p, g); print("→", p, len(items), "/ 全部", len(load(cls, nmin)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    cmd = sys.argv[1]
    if cmd == "scan":
        scan(float(o.get("thr", 0.75)))
    else:
        sheet(o.get("cls", "N0,N1,N2,N3").split(","), int(o.get("n", 48)), int(o.get("seed", 0)), float(o.get("nmin", 0)))
