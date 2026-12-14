# -*- coding: utf-8 -*-
"""彩色 hotspot 跨畫面非極大值抑制（11/24）。
假設：彩色答案的同一片實體面板只在「最明顯的畫面」標 hotspot（Codex multiview trackmean 讓選片在各畫面一致 → hotspot −0.0755；
訓練灰階 GT 各畫面一致，但彩色測試 GT 不一致）。目前 900 個彩色選片有 546 個在直接對齊的其他畫面也被選。
規則（不看答案、不指定影像）：
  - 對齊：mv_register.py 的彩色畫面配對（SIFT + RANSAC 單應性），面板中心投影到另一張圖、最近面板中心 < 0.35 × 面板短邊 = 同一片（只用直接配對，不做遞移）
  - 分數：preds_test_tta.json 的混合分數（10/20 最佳組合：hot_cc、an_knn、vlm_avg、vlm8_avg、vlmI_avg3、q38_avg3，權重 1.5、1.5、0.5、0.5、0.5、1.5，百分位排名加權）
  - 一個 hotspot 選片若有直接對應的面板也是 hotspot 且分數較高 → 改回 solar_panel（拿掉理由），不補新的
  - refill=N：拿掉後依同一分數補回彩色 hotspot 到 N 個（候選 = 目前不是 hotspot、而且直接對應的面板都不是 hotspot 的彩色面板；
    補進後它的對應面板也不再補）。理由用現有彩色 hotspot 最常見的那句（彩色 hotspot 全部共用一句）。
用法：python color_view_nms.py base=<輸入> out=<輸出> [refill=900]
"""
import collections, hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIELDS = ("hot_cc", "an_knn", "vlm_avg", "vlm8_avg", "vlmI_avg3", "q38_avg3")
WEIGHTS = (1.5, 1.5, 0.5, 0.5, 0.5, 1.5)


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def pct_rank(x):
    o = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return o / max(len(x) - 1, 1)


def short(o):
    c = np.array(poly(o["points"]).minimum_rotated_rectangle.exterior.coords)[:3]
    return min(np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1]))


def main(base, out, refill=None):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    T = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    items = [o for k in sorted(T) for o in T[k] if o.get("color")]
    R = np.zeros(len(items))
    for f, w in zip(FIELDS, WEIGHTS):
        R += w * pct_rank(np.array([o[f] for o in items], float))
    for o, r in zip(items, R):
        o["_s"] = float(r)
    # 目前的彩色框 → 分數（和分數檔的框 IoU 最大且 ≥ 0.5）
    score = {}
    for k in sorted(S):
        if K.get(k) != "IRcol_dense":
            continue
        TP = [(poly(o["points"]), o["_s"]) for o in T[k] if o.get("color")]
        for i, o in enumerate(S[k]):
            g = poly(o["points"]); best, s = 0.5, -1.0
            for h, sc in TP:
                if g.intersects(h):
                    v = g.intersection(h).area / g.union(h).area
                    if v >= best:
                        best, s = v, sc
            score[(k, i)] = s
    # 直接對應
    nb = collections.defaultdict(set)
    for pr in json.load(open(os.path.join(HERE, "mv_pairs_color.json"), encoding="utf-8")):
        a, b, H = pr["a"], pr["b"], np.array(pr["H"])
        if not S.get(a) or not S.get(b):
            continue
        CA = np.array([np.asarray(o["points"], float).mean(0) for o in S[a]])
        CB = np.array([np.asarray(o["points"], float).mean(0) for o in S[b]])
        sb = np.median([short(o) for o in S[b]])
        P = np.c_[CA, np.ones(len(CA))] @ H.T; P = P[:, :2] / P[:, 2:3]
        for i, p in enumerate(P):
            d = np.linalg.norm(CB - p, axis=1); j = int(d.argmin())
            if d[j] < 0.35 * sb:
                nb[(a, i)].add((b, j)); nb[(b, j)].add((a, i))
    hot = {(k, i) for k in S if K.get(k) == "IRcol_dense" for i, o in enumerate(S[k]) if o["label"] == "hotspot"}
    drop = {x for x in hot if any(y in hot and score[y] > score[x] for y in nb[x])}
    st = collections.Counter()
    for k, i in sorted(drop):
        o = S[k][i]
        S[k][i] = {"label": "solar_panel", "points": o["points"]}
        st["hotspot → solar_panel"] += 1
    st["color hotspots before"] = len(hot); st["after"] = len(hot) - len(drop)
    if refill:
        reasons = collections.Counter(S[k][i].get("reason") for k, i in hot - drop if S[k][i].get("reason"))
        reason = reasons.most_common(1)[0][0]
        cur = hot - drop
        cand = sorted(((score[x], x) for x in score if x not in hot), key=lambda t: (-t[0], t[1]))
        for sc, x in cand:
            if len(cur) >= refill:
                break
            if any(y in cur for y in nb[x]):
                st["refill skipped (view already picked)"] += 1; continue
            k, i = x
            S[k][i] = {"label": "hotspot", "points": S[k][i]["points"], "reason": reason}
            cur.add(x); st["refill added"] += 1
        st["after refill"] = len(cur)
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], int(o["refill"]) if "refill" in o else None)
