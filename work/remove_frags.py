# -*- coding: utf-8 -*-
"""方法 B：刪除「藏在別的框裡」的小碎片（11/17 晚）。
條件：solar_panel、面積 < 0.3 倍同圖中位、≥ 85% 面積落在另一個框內。官方算法裡這種框會指派到同一個 GT → 重複 → s = 0（純誤報）。
訓練 GT 幾乎不標這麼小的碎片（< 0.1 倍：EO 4 / 29,895、近拍 3 / 7,536）。kinds= 限定影像類別（預設只做彩色，方便從排行榜判讀）。
用法：python remove_frags.py base=FINAL_submission_cf2_grid2.json out=submission_B_frag.json [kinds=IRcol_dense]
"""
import collections, hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(base, out, kinds_sel):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    st = collections.Counter(); log = []
    for k, objs in S.items():
        if kinds[k] not in kinds_sel:
            continue
        P = [Polygon(o["points"]).buffer(0) for o in objs]
        med = np.median([p.area for p in P if p.area > 0]) if P else 0
        drop = set()
        for j, (o, p) in enumerate(zip(objs, P)):
            if o["label"] != "solar_panel" or p.area <= 0 or p.area >= 0.3 * med:
                continue
            if max((p.intersection(q).area / p.area for i, q in enumerate(P) if i != j and i not in drop and q.area > p.area), default=0) >= 0.85:
                drop.add(j)
        if drop:
            S[k] = [o for j, o in enumerate(objs) if j not in drop]
            st[kinds[k]] += len(drop); log.append((k, sorted(drop)))
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), log, "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_cf2_grid2.json"), o["out"], set(o.get("kinds", "IRcol_dense").split(",")))
