# -*- coding: utf-8 -*-
"""方法 I：補影像邊緣「被截得很窄、完全沒框到」的面板（11/20）。
前景未覆蓋掃描降到 0.1～0.5 倍中位、只看碰影像邊、填滿 ≥ 70% 的區塊 → 10 塊，逐張目視 4 塊是真的漏框：
  EO test_211 / 393 / 586 最右邊那欄被截窄的面板（同一欄上下排都有框，只有這片沒有）、test_393 最上排一片截斷面板。
其餘 6 塊不補（093 / 423 / 586 上緣 / 383 是相鄰框太窄或 G 拆分留下的縫 → 補新框會重複；483 / 611 那裡已有歪框）。
做法：起始 = 掃描到的未覆蓋矩形（掃描時框外擴 2 px，這裡補回 2 px）→ 三尺寸四角模型修正 1 次；
修正後和起始 IoU < 0.7（被拉走）就用起始矩形；裁到影像內；和現有框重疊 ≤ 15% 才加。
用法：python edge_sliver_add.py base=submission_FGH.json out=submission_FGHI.json
"""
import hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
from grid_smooth import order

TAGS = ("_sp", "_s192sp", "_s256sp")
# (影像, [x, y, w, h])：uncovered 掃描（0.1～0.5 倍中位、碰邊）的矩形
ADDS = [("test/EO/image/test_211.jpg", [1887, 43, 33, 143]), ("test/EO/image/test_393.jpg", [1628, 0, 81, 59]),
        ("test/EO/image/test_393.jpg", [1881, 61, 39, 141]), ("test/EO/image/test_586.jpg", [1883, 86, 37, 143])]


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def main(base, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    changes = []
    for k, (x, y, w, h) in ADDS:
        mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        B = box(0, 0, W, H)
        seed = np.array([[x - 2, y - 2], [x + w + 2, y - 2], [x + w + 2, y + h + 2], [x - 2, y + h + 2]], float)
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        rs = [Q.refine(n, img, [seed.tolist()], iters=1)[0] for n in nets[mod]]
        g = poly(order(sum(rs) / len(rs)).tolist()).intersection(B)
        g0 = Polygon(seed).intersection(B)
        iou = g.intersection(g0).area / g.union(g0).area
        used = "修正後"
        if iou < 0.7:
            g, used = g0, "起始矩形"
        P = [poly(o["points"]) for o in S[k]]
        ov = max([g.intersection(p).area / g.area for p in P if g.intersects(p)] or [0.0])
        ok = ov <= 0.15
        print("%s %s：%s（和起始 IoU %.2f）、和現有框重疊 %.3f → %s" % (k.split("/")[-1], [x, y, w, h], used, iou, ov, "採用" if ok else "不採用"))
        if not ok:
            continue
        pts = [[round(float(a), 2), round(float(b), 2)] for a, b in list(g.exterior.coords)[:-1]]
        S[k] = S[k] + [{"label": "solar_panel", "points": pts}]
        changes.append(dict(key=k, rect=[x, y, w, h], new=pts, used=used))
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "edge_sliver_add_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "submission_FGH.json"), o["out"])
