# -*- coding: utf-8 -*-
"""影像邊上的細條面板（11/17）：官方召回每個 GT 算一次、不看面積 → 漏掉一條細條和漏掉一整片扣一樣多。
1. 訓練集 GT：碰到影像邊的面板，面積 / 同圖面板中位面積的分布（GT 會標到多小？）
2. 最終檔（測試集）：碰到影像邊的預測框同樣的分布，依 EO / 灰階近拍 / 灰階密集 / 彩色比較
   如果 GT 有很多 < 0.3 倍的細條、而我們的預測很少 → 可能漏抓。
用法：python sliver_check.py [file=FINAL_submission_IRsp3_clip_cf2.json]
"""
import collections, glob, json, os, sys
import numpy as np
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BINS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.8)


def stats(polys, W, H):
    """回傳碰到影像邊（任一頂點離邊 ≤ 1.5 px）的框的面積比例（相對同圖中位面積）。"""
    P = []
    for p in polys:
        if len(p) < 3:
            continue
        g = Polygon(p); g = g if g.is_valid else g.buffer(0)
        if g.area > 0:
            P.append((g.area, min(min(x, y, W - x, H - y) for x, y in p)))
    if len(P) < 3:
        return [], 0
    med = np.median([a for a, _ in P])
    return [a / med for a, d in P if d <= 1.5], len(P)


def show(name, ratios, n_all, n_img):
    r = np.array(ratios)
    print("%-22s 影像 %4d 框 %6d 碰邊 %5d (%.1f%%) | 碰邊框面積比例：" % (name, n_img, n_all, len(r), 100 * len(r) / max(n_all, 1)) +
          "  ".join("<%.2f %4d" % (b, (r < b).sum()) for b in BINS) + "  | 每千框 <0.3：%.1f" % (1000 * (r < 0.3).sum() / max(n_all, 1)))


def main(fn):
    kinds_tr = collections.defaultdict(lambda: [[], 0, 0])
    for mod in ("EO", "IR"):
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        for f in glob.glob(os.path.join(ROOT, "9_16_train_set", "train", mod, "label", "*.json")):
            d = json.load(open(f, encoding="utf-8"))
            polys = [s["points"] for s in d["shapes"]]
            r, n = stats(polys, W, H)
            if not n:
                continue
            kind = mod if mod == "EO" else ("IR_dense" if n >= 60 else "IR_close")
            k = kinds_tr[kind]; k[0] += r; k[1] += n; k[2] += 1
    print("== 訓練集 GT")
    for kind, (r, n, m) in sorted(kinds_tr.items()):
        show(kind, r, n, m)
    S = json.load(open(os.path.join(ROOT, fn), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    kt = collections.defaultdict(lambda: [[], 0, 0])
    for k, objs in S.items():
        W, H = (1920, 1080) if "/EO/" in k else (640, 512)
        r, n = stats([o["points"] for o in objs], W, H)
        if not n:
            continue
        x = kt[kinds[k]]; x[0] += r; x[1] += n; x[2] += 1
    print("== 測試集最終檔 %s" % fn)
    for kind, (r, n, m) in sorted(kt.items()):
        show(kind, r, n, m)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("file", "FINAL_submission_IRsp3_clip_cf2.json"))
