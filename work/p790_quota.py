# -*- coding: utf-8 -*-
"""以 Codex 的 protected790 檔案（排行榜 0.8731723，目前最高）為基礎，改彩色 hotspot 數量（10/24）。

兩邊一直固定 900 片；palette-DG 讓邊界選得更準後，F1 最佳數量可能改變。
做法：提交檔的彩色物件 ↔ preds 面板（外框 IoU 一對一配對）→ 混合分數 bl = 0.75 rank(主版本 mix) + 0.25 rank(hot_pdg)
  +N：在 p790 是 solar_panel 的彩色面板中（偵測 conf ≥ 0.65），依 bl 加 N 片 hotspot
  −N：在 p790 的彩色 hotspot 中（不含主版本 mix 前 790 名），依 bl 拿掉最低的 N 片
用法：python p790_quota.py n=20   → ../submission_TC_p790n920_eoFixA.json、../submission_TC_p790n880_eoFixA.json
"""
import json, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon
from pdg_blend import rank01
from screen import _load

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = __import__("ext_path").dev(r"D:\codextaiyang\results\submission_pv_palette_dg_protected790_pool1400.json")


def poly(p):
    P = Polygon(p)
    return P if P.is_valid else P.buffer(0)


def match(sub_objs, pts):
    A = [poly(o["points"]) for o in sub_objs]; Bp = [poly(p) for p in pts]
    M = np.zeros((len(A), len(Bp)))
    for i, a in enumerate(A):
        for j, b in enumerate(Bp):
            if a.intersects(b):
                inter = a.intersection(b).area
                M[i, j] = inter / (a.area + b.area - inter)
    r, c = linear_sum_assignment(-M)
    return {int(i): int(j) for i, j in zip(r, c) if M[i, j] >= 0.5}


def main(n):
    C = _load(); d, keys, B = C["d"], C["keys"], C["B"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    reasons = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    X = json.load(open(SRC, encoding="utf-8"))
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    bl = 0.75 * rank01(mix) + 0.25 * rank01(np.array([d[k][j]["hot_pdg"] for k, j in keys]))
    order = np.argsort(-mix, kind="stable"); mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    idx = {kj: i for i, kj in enumerate(keys)}
    rows = []   # (key, sub_index, keys index, label)
    unmatched = 0
    for k in {k for k, _ in keys}:
        js = [j for j, o in enumerate(d[k]) if o.get("color")]
        sub_ix = [i for i, o in enumerate(X[k]) if o["label"] in ("solar_panel", "hotspot")]
        mp = match([X[k][i] for i in sub_ix], [sel[k][j]["points"] for j in js])
        unmatched += len(sub_ix) - len(mp)
        for a, b in mp.items():
            rows.append((k, sub_ix[a], idx[(k, js[b])], X[k][sub_ix[a]]["label"]))
    hot = [r for r in rows if r[3] == "hotspot"]
    sol = [r for r in rows if r[3] == "solar_panel" and d[keys[r[2]][0]][keys[r[2]][1]]["conf"] >= 0.65]
    print("配對：彩色提交物件 %d（hotspot %d），對不到 %d" % (len(rows), len(hot), unmatched))
    S790 = {keys[r[2]] for r in hot}
    print("p790 vs 主版本：換 %d；換進已知假 %d、換出已知真 %d" % (len(S790 - B), len((S790 - B) & C["lf"]), len((B - S790) & C["lt"])))
    add = sorted(sol, key=lambda r: -bl[r[2]])[:n]
    rem = sorted([r for r in hot if mrank[r[2]] > 790], key=lambda r: bl[r[2]])[:n]
    # pdgsc25 的教訓：palette-DG 從深層（主版本 901～1,400 名）挑出的面板多半是真的 → 依 palette-DG 機率再加 n 片
    pdg = np.array([d[k][j]["hot_pdg"] for k, j in keys])
    addp = sorted([r for r in sol if 900 < mrank[r[2]] <= 1400], key=lambda r: -pdg[r[2]])[:n]
    for name, ch, lab in (("p790n%d" % (900 + n), add, "hotspot"), ("p790n%d" % (900 - n), rem, "solar_panel"),
                          ("p790p%d" % (900 + n), addp, "hotspot")):
        out = json.loads(json.dumps(X))
        for k, i, _, _ in ch:
            o = out[k][i]; o["label"] = lab
            if lab == "hotspot":
                crack = any(x["label"] == "crack" for x in out.get(k.replace("/IR/", "/EO/"), []))
                o["reason"] = reasons["hotspot_eo_crack" if crack else "hotspot_eo_ok"]
            else:
                o.pop("reason", None)
        kj = {keys[r[2]] for r in ch}
        print("%s：改 %d 片｜主版本名次 %s｜palette-DG 機率中位數 %.3f｜已知真 %d、已知假 %d" % (
            name, len(ch), sorted(int(mrank[r[2]]) for r in ch), np.median([d[keys[r[2]][0]][keys[r[2]][1]]["hot_pdg"] for r in ch]),
            len(kj & C["lt"]), len(kj & C["lf"])))
        json.dump(out, open(os.path.join(ROOT, "submission_TC_%s_eoFixA.json" % name), "w", encoding="utf-8"),
                  ensure_ascii=False, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("n", 20)))
