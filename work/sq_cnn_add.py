# -*- coding: utf-8 -*-
"""12/1 晚 主線：方框 CNN（sq_cnn.py）→ 後處理 → 只加候選。全自動、不讀排行榜已知集。
後處理（sq_cnn_hits.json → hits_f）：p ≥ 0.999；中心半徑 4 px 內沒有黑色暗縫（灰階 < 50）；中心 3×3 平均 ≥ 200。
面板指派：命中點到各面板多邊形的有號距離最大者，距離 ≥ −4 px 才算。
候選：base 沒選的彩色面板中有方框者、偵測信心 ≥ 0.65 → 全部改標 hotspot（理由句同 conan_cx_build）。
用法：python sq_cnn_add.py base=<提交檔> out=<輸出> [pmin=0.999] [src=sq_cnn_hits.json（第 2 輪：sq_cnn_hits_r2.json）]
"""
import collections, hashlib, json, os, sys
import numpy as np
import cv2
import color_base
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def filtered(pmin=0.999, src="sq_cnn_hits.json"):
    H = json.load(open(os.path.join(HERE, src)))
    yy, xx = np.mgrid[-4:5, -4:5]; disk = (yy ** 2 + xx ** 2) <= 16
    out = {}
    for k, hs in H.items():
        im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
        gp = cv2.copyMakeBorder(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), 8, 8, 8, 8, cv2.BORDER_CONSTANT)
        out[k] = [[cx, cy, p] for cx, cy, p in hs if p >= pmin and not (gp[cy + 4:cy + 13, cx + 4:cx + 13][disk] < 50).any()
                  and gp[cy + 7:cy + 10, cx + 7:cx + 10].mean() >= 200]
    json.dump(out, open(os.path.join(HERE, src.replace(".json", "_f.json")), "w"))
    return out


def panels(H, sel, by):
    P = {}
    for k, hs in H.items():
        polys = {j: np.asarray(sel[k][j]["points"], np.float32) for j in by[k]}
        for cx, cy, p in hs:
            j = max(polys, key=lambda j: cv2.pointPolygonTest(polys[j], (float(cx), float(cy)), True))
            if cv2.pointPolygonTest(polys[j], (float(cx), float(cy)), True) >= -4:
                P[(k, j)] = max(P.get((k, j), 0), p)
    return P


def main(base, out, pmin=0.999, src="sq_cnn_hits.json"):
    d, keys, sel, by = color_base.load()
    P = panels(filtered(pmin, src), sel, by)
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    L = sorted(x for x in P if x not in cur and x in kj2obj and d[x[0]][x[1]]["conf"] >= 0.65)
    reason = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj2obj[x]]).most_common(1)[0][0]
    for x in L:
        kk, i = kj2obj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    json.dump(S, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("方框面板 %d（已選 %d）；新增 %d → %s（SHA-256 %s）" % (len(P), len([x for x in P if x in cur]), len(L), out,
          hashlib.sha256(open(os.path.join(ROOT, out), "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], float(o.get("pmin", 0.999)), o.get("src", "sq_cnn_hits.json"))
