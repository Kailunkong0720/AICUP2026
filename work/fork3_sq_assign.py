# -*- coding: utf-8 -*-
"""[fork-3] 12/01 晚：方框 → 面板指派稽核（主線交辦；只出統計與建議，不出檔）。
目前規則（sq_cnn_add.panels）：方框中心到各面板多邊形的有號距離最大者（≥ −4 px 才算）。
邊界方框：最佳面板距離 d1 ∈ [−4, +2] 且第二近面板距離 d2 ≥ −6（兩片面板交界）；d1 ∈ [−4, +2] 但沒有第二片 = 陣列外緣。
熱暈判斷：灰階（cv2 BGR→GRAY）在中心半徑 5–14 px 的環內，各面板（多邊形內）的「超出該面板中位亮度」總量
  halo_j = Σ max(0, G − median_j)；熱暈主要在 halo 較大的那片；比值 < 1.5 視為不確定。
  另記方框中心 3×3 落在哪片面板內（亮斑本身）。
資料：work/sq_cnn_hits_r2_f.json（第 2 輪 CNN 過濾後）；狀態對照 CN65 與 R2 檔。
用法：python fork3_sq_assign.py [src=sq_cnn_hits_r2_f.json]
"""
import collections, json, os, sys
import numpy as np
import cv2
import color_base
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SCR = r"C:\Users\admin\AppData\Local\Temp\claude\88a38d2c849132b2\7ea15a75-ed38-446f-a3c0-79c6363d476b\scratchpad"
CN65 = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65.json"
R2 = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2.json"


def main(src):
    d, keys, sel, by = color_base.load()
    H = json.load(open(os.path.join(HERE, src)))
    cn, _ = color_hot(json.load(open(os.path.join(ROOT, CN65), encoding="utf-8")), d, sel, by)
    r2, _ = color_hot(json.load(open(os.path.join(ROOT, R2), encoding="utf-8")), d, sel, by)
    yy, xx = np.mgrid[-14:15, -14:15]; ann = ((yy ** 2 + xx ** 2) >= 25) & ((yy ** 2 + xx ** 2) <= 196)
    rows = []; n_all = 0
    for k, hs in H.items():
        if not hs:
            continue
        im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
        G = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32); Hh, W = G.shape
        polys = {j: np.asarray(sel[k][j]["points"], np.float32) for j in by[k]}
        masks = {}
        for cx, cy, p in hs:
            n_all += 1
            ds = sorted(((cv2.pointPolygonTest(P, (float(cx), float(cy)), True), j) for j, P in polys.items()), reverse=True)
            (d1, j1), (d2, j2) = ds[0], ds[1] if len(ds) > 1 else (-1e9, None)
            if not (-4 <= d1 <= 2):
                continue
            kind = "交界" if d2 >= -6 else "外緣"
            halo = {}
            for j in [j1] + ([j2] if j2 is not None and d2 >= -6 else []):
                if j not in masks:
                    m = np.zeros(G.shape, np.uint8); cv2.fillPoly(m, [np.round(polys[j]).astype(np.int32)], 1); masks[j] = m.astype(bool)
                med = float(np.median(G[masks[j]]))
                ys, xs = yy[ann] + int(round(cy)), xx[ann] + int(round(cx))
                ok = (ys >= 0) & (ys < Hh) & (xs >= 0) & (xs < W)
                ys, xs = ys[ok], xs[ok]; inm = masks[j][ys, xs]
                halo[j] = float(np.maximum(0, G[ys[inm], xs[inm]] - med).sum())
            cin = [j for j, P in polys.items() if cv2.pointPolygonTest(P, (float(cx), float(cy)), False) >= 0]
            if kind == "交界":
                hi, lo = (j1, j2) if halo[j1] >= halo[j2] else (j2, j1)
                ratio = (halo[hi] + 1) / (halo[lo] + 1)
                verdict = "不確定" if ratio < 1.5 else ("同目前" if hi == j1 else "改指派")
            else:
                hi, ratio, verdict = j1, np.inf, "外緣"
            rows.append(dict(k=k, cx=cx, cy=cy, p=p, d1=round(d1, 1), j1=j1, d2=round(d2, 1), j2=j2, kind=kind, halo=halo, hi=hi,
                             ratio=round(ratio, 2) if np.isfinite(ratio) else None, verdict=verdict, center_in=cin,
                             j1_cn=(k, j1) in cn, j2_cn=(k, j2) in cn if j2 is not None else None,
                             j1_r2=(k, j1) in r2, j2_r2=(k, j2) in r2 if j2 is not None else None))
    json.dump(rows, open(os.path.join(HERE, "fork3_sq_assign.json"), "w"), ensure_ascii=False)
    c = collections.Counter(r["verdict"] for r in rows)
    print("方框 %d 個；中心距最佳面板 −4～+2 px 的 %d 個：%s" % (n_all, len(rows), dict(c)))
    rv = [r for r in rows if r["verdict"] == "改指派"]
    print("建議改指派 %d 個：其中「熱暈那片」在 CN65 已是 hotspot %d、在 R2 已是 %d；目前指派那片在 CN65 是 hotspot %d、R2 %d" % (
        len(rv), sum(r["j2_cn"] for r in rv), sum(r["j2_r2"] for r in rv), sum(r["j1_cn"] for r in rv), sum(r["j1_r2"] for r in rv)))
    same = [r for r in rows if r["verdict"] == "同目前"]
    print("同目前 %d 個：其中隔壁那片在 R2 也被標成 hotspot %d（可能是只因方框靠近而被多加？需看）" % (len(same), sum(bool(r["j2_r2"]) for r in same)))
    for r in rows:
        if r["kind"] == "交界":
            print("  %-12s (%5.1f,%5.1f) d1 %+5.1f j%-3d｜d2 %+5.1f j%-3d｜halo %s → %s（比 %s）｜中心在 %s｜CN65 j1/j2 %s/%s、R2 %s/%s" % (
                r["k"].split("/")[-1], r["cx"], r["cy"], r["d1"], r["j1"], r["d2"], r["j2"],
                {j: int(v) for j, v in r["halo"].items()}, r["verdict"], r["ratio"], r["center_in"], int(r["j1_cn"]), int(bool(r["j2_cn"])), int(r["j1_r2"]), int(bool(r["j2_r2"]))))
    # 拼圖：目前指派 = 綠、隔壁 = 青；標註判斷
    tiles = []
    for r in [r for r in rows if r["kind"] == "交界"]:
        im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *r["k"].split("/")), np.uint8), 1)
        a = im.copy()
        cv2.polylines(a, [np.round(np.asarray(sel[r["k"]][r["j1"]]["points"])).astype(np.int32)], True, (0, 255, 0), 1)
        cv2.polylines(a, [np.round(np.asarray(sel[r["k"]][r["j2"]]["points"])).astype(np.int32)], True, (255, 255, 0), 1)
        cx, cy, R = int(r["cx"]), int(r["cy"]), 24; t = np.zeros((2 * R, 2 * R, 3), np.uint8)
        y0, x0 = max(0, cy - R), max(0, cx - R); cc = a[y0:cy + R, x0:cx + R]
        t[y0 - (cy - R):y0 - (cy - R) + cc.shape[0], x0 - (cx - R):x0 - (cx - R) + cc.shape[1]] = cc
        t = cv2.resize(t, (144, 144), interpolation=cv2.INTER_NEAREST)
        lab = {"同目前": "keep", "改指派": "MOVE", "不確定": "?"}[r["verdict"]]
        cv2.putText(t, "%s %s %.1f" % (r["k"].split("/")[-1][5:8], lab, r["ratio"]), (2, 138), 0, 0.42, (0, 255, 255), 1)
        tiles.append(t)
    if tiles:
        while len(tiles) % 8:
            tiles.append(np.zeros((144, 144, 3), np.uint8))
        g = np.concatenate([np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles), 8)], 0)
        cv2.imwrite(os.path.join(SCR, "sq_assign_boundary.jpg"), g); print("拼圖 →", os.path.join(SCR, "sq_assign_boundary.jpg"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("src", "sq_cnn_hits_r2_f.json"))
