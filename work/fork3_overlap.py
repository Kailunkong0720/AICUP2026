# -*- coding: utf-8 -*-
"""[fork-3] 12/02：最終檔的重疊框結構檢查（主線交辦；全自動、可解釋）。
一片面板只該有一個框（solar_panel / hotspot / crack 都是面板層級的框）。若框 a 有 ≥ 99% 面積落在框 b 內、且 IoU(a, b) < 0.5，
代表其中一個是結構錯誤：
  - a 遠小於該圖面板面積中位數（< 0.6×）而 b 正常（0.6–1.6×），或 a < 0.2×（不可能是一片面板）→ a 是「碎片」→ 刪 a；
    若 a 是 hotspot、b 是 solar_panel 且 b 正常大小 → 把 b 改成 hotspot（沿用 a 的理由），保住熱點判斷；
  - b 遠大於中位數（> 1.6×，合併多片）而 a 正常 → b 是「合併框」→ 只列出、不自動修（需要重切，交主線判斷）；
  - 其他（兩者都正常或都異常）→ 只列出。
面積中位數 = 同一張圖內同模態（EO / IR）所有框面積的中位數。
用法：python fork3_overlap.py scan [cont=0.99] [iou=0.5] [base=…CALADD20.json]
      python fork3_overlap.py fix  [base=…] → <base>_OVFIX.json（只套用「碎片」規則；檔名存在就停止）
"""
import collections, hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
BASE = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20.json"


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def scan(base, cont=0.99, iou_max=0.5, verbose=True):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    rows = []
    for k, objs in S.items():
        if len(objs) < 2:
            continue
        G = [poly(o["points"]) for o in objs]; A = np.array([g.area for g in G]); med = float(np.median(A)) if len(A) else 1.0
        bounds = [g.bounds for g in G]
        for a in range(len(objs)):
            for b in range(len(objs)):
                if a == b or A[a] <= 0 or A[a] > A[b]:
                    continue
                xa0, ya0, xa1, ya1 = bounds[a]; xb0, yb0, xb1, yb1 = bounds[b]
                if xa1 < xb0 or xb1 < xa0 or ya1 < yb0 or yb1 < ya0:
                    continue
                inter = G[a].intersection(G[b]).area
                c = inter / A[a]
                if c < cont:
                    continue
                iou = inter / (A[a] + A[b] - inter)
                if iou >= iou_max:
                    continue
                ra, rb = A[a] / med, A[b] / med
                if (ra < 0.6 and 0.6 <= rb <= 1.6) or ra < 0.2:
                    kind = "碎片"                                    # < 0.2× 中位數的框不可能是一片面板（12/02 test_412 #19 = 0.06×）
                elif rb > 1.6 and 0.6 <= ra <= 1.6:
                    kind = "合併框"
                else:
                    kind = "其他"
                rows.append(dict(k=k, a=a, b=b, la=objs[a]["label"], lb=objs[b]["label"], cont=round(c, 3), iou=round(iou, 3),
                                 ra=round(ra, 2), rb=round(rb, 2), kind=kind))
    if verbose:
        print("%s：包含 ≥ %.2f 且 IoU < %.2f 的框對 %d 組｜%s｜標籤組合 %s" % (base[-40:], cont, iou_max, len(rows),
              dict(collections.Counter(r["kind"] for r in rows)), dict(collections.Counter("%s⊂%s" % (r["la"], r["lb"]) for r in rows))))
        for r in rows:
            print("  %-26s #%-3d %-11s（%.2f×中位）⊂ #%-3d %-11s（%.2f×）包含 %.3f IoU %.3f → %s" % (
                r["k"].split("/")[-1] + ("（EO）" if "/EO/" in r["k"] else "（IR）"), r["a"], r["la"], r["ra"], r["b"], r["lb"], r["rb"], r["cont"], r["iou"], r["kind"]))
    return rows, S


def fix(base):
    rows, S = scan(base)
    out = base.replace(".json", "_OVFIX.json"); path = os.path.join(ROOT, out)
    if os.path.exists(path):
        raise SystemExit("檔名已存在，不覆蓋：" + out)
    drop = collections.defaultdict(set); n_rel = 0
    for r in rows:
        if r["kind"] != "碎片":
            continue
        k, a, b = r["k"], r["a"], r["b"]
        if S[k][a]["label"] == "hotspot" and S[k][b]["label"] == "solar_panel" and 0.6 <= r["rb"] <= 1.6:   # 大框正常大小才轉移熱點標記
            S[k][b] = {"label": "hotspot", "points": S[k][b]["points"], "reason": S[k][a]["reason"]}; n_rel += 1
        drop[k].add(a)
    for k, idx in drop.items():
        S[k] = [o for i, o in enumerate(S[k]) if i not in idx]
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）刪碎片 %d、大框改 hotspot %d" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper(),
          sum(len(v) for v in drop.values()), n_rel))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "scan":
        scan(o.get("base", BASE), float(o.get("cont", 0.99)), float(o.get("iou", 0.5)))
    else:
        fix(o.get("base", BASE))
