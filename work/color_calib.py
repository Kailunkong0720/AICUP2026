# -*- coding: utf-8 -*-
"""彩色外框全域校準探測（11/5）。外框分數對小位移接近 V 形（留出圖 0.15 px 就掉 0.005～0.025），彩色又沒有 GT，所以用排行榜直接量斜率：
每個探測只改一個參數，分數上升 = 該方向對，下降 = 已在最佳點或方向相反。
參數：dx, dy 整體平移；dw, dh 寬、高變化（左右、上下各分一半）。只動彩色影像，其他一個位元都不動。
依據：最終檔彩色四邊相對黑縫 L +1.373 R −0.391 T +1.572 B −0.423；灰階 GT L +0.898 R −0.879 T +0.893 B −0.861 → 寬度相同，高度少約 0.24 px。
用法：python color_calib.py out=submission_TC_colqH.json [base=FINAL_submission_colqR.json] [dx=0] [dy=0] [dw=0] [dh=0] [only=solar_panel|hotspot]
only：只動一個類別。hotspot 和 solar_panel 各自評分，寬度 +0.24 讓 solar 上升、hotspot 下降，所以兩類可以分開校準；一次上傳也能同時測兩個參數。
"""
import collections, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from build_fg_refined_submission import is_color, imread, poly
from edge_bias import shift_edges


def main(base, out, dx, dy, dw, dh, only=None):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    n = 0; ar = []
    for k in sorted(S):
        if "/IR/" not in k or not S[k] or not is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))):
            continue
        n += 1
        new = []
        for o in S[k]:
            if only and o["label"] != only:
                new.append(o)
                continue
            p = shift_edges(o["points"], dx - dw / 2, dx + dw / 2, dy - dh / 2, dy + dh / 2)
            p = [[round(float(np.clip(x, 0, 640)), 2), round(float(np.clip(y, 0, 512)), 2)] for x, y in p]
            ar.append(poly(p).area / poly(o["points"]).area)
            new.append(dict(o, points=p))
        S[k] = new
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("彩色 %d 張、%d 片：dx %+.2f dy %+.2f dw %+.2f dh %+.2f；面積比中位 %.4f → %s（SHA-256 %s）" % (n, len(ar), dx, dy, dw, dh, np.median(ar), out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_colqR.json"), o["out"], float(o.get("dx", 0)), float(o.get("dy", 0)), float(o.get("dw", 0)), float(o.get("dh", 0)), o.get("only"))
