# -*- coding: utf-8 -*-
"""12/1 主線：方框標記（sq_marker.py）是不是 hotspot 訊號 —— 只做評估，不挑個別面板。
比較（每個門檻 t：面板內最強方框分數 ≥ t 才算「有方框」）：
  ① 目前最終檔 CX80_CL 的彩色 hotspot 選片 vs 沒選的彩色面板：有方框比例
  ② 排行榜反推已知真 KT / 已知假 KF（syn_eval.known；只拿來評估）：有方框比例
  ③ CX 各段（A80 之後 f3 第 1–20 … 121–140 名；排行榜：61–80 約一半真、81–100 約 15%、121–140 幾乎全假）
用法：python sq_marker_eval.py
"""
import json, os, collections
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def panel_max(hits="sq_marker_hits.json"):
    import color_base
    d, keys, sel, by = color_base.load()
    H = json.load(open(os.path.join(HERE, hits)))
    M = {}
    for k in by:
        for j in by[k]:
            poly = np.asarray(sel[k][j]["points"], np.float32)
            v = [h[4] for h in H.get(k, []) if cv2.pointPolygonTest(poly, (float(h[0]), float(h[1])), False) >= 0]
            M[(k, j)] = max(v) if v else 0.0
    return M, d, keys, sel, by


def main(hits="sq_marker_hits.json", ts="14,18,22,26,30,35"):
    from fs_eval import color_hot
    import syn_eval, conan_cx_build as CB
    M, d, keys, sel, by = panel_max(hits)
    S = json.load(open(os.path.join(ROOT, "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL.json"), encoding="utf-8"))
    picks, _ = color_hot(S, d, sel, by)
    _, _, _, _, _, KT, KF = syn_eval.known()
    L0 = CB.ranking("FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json", 1400)[0]
    segs = [("f3 %d–%d" % (a + 1, a + 20), set(L0[a:a + 20])) for a in range(0, 140, 20)]
    allk = set(M)
    rate = lambda X, t: (sum(M.get(x, 0) >= t for x in X), len(X))
    for t in [float(x) for x in ts.split(",")]:
        line = ["t=%g" % t]
        for nm, X in [("選片", picks & allk), ("未選", allk - picks), ("KT", KT & allk), ("KF", KF & allk)] + segs:
            a, n = rate(X, t)
            line.append("%s %d/%d(%.0f%%)" % (nm, a, n, 100.0 * a / max(n, 1)))
        print("  ".join(line), flush=True)


if __name__ == "__main__":
    import sys
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
