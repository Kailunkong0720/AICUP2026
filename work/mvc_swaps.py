# -*- coding: utf-8 -*-
"""以多視角一致性分數 hot_mvc 做「保護 + 邊界換片」（10/27，規則在看結果前訂好）。

基礎 = FINAL_submission_fg_col0.5t_gadq.json（Public 0.8798597）。只動彩色 hotspot 標籤，外框不動。
  受保護：主版本 mix 前 790 名
  可換出：目前選中、主版本名次 > 790 的彩色 hotspot
  可換進：未選中、主版本名次 ≤ 1,400、偵測信心 ≥ 0.65 的彩色面板
  依 hot_mvc 排名：最差的可換出 ↔ 最好的可換進 逐對交換，換進者的 hot_mvc 排名需高出 margin，最多 K 對
用法：python mvc_swaps.py K=30 [margin=0.05] [field=hot_mvc]
"""
import json, os, sys
import numpy as np
from p790_quota import match
from pdg_blend import rank01
from screen import _load

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "FINAL_submission_fg_col0.5t_gadq.json")


def main(K, margin, field):
    C = _load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    reasons = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    S = json.load(open(BASE, encoding="utf-8"))
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    order = np.argsort(-mix, kind="stable"); mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    r = rank01(np.array([d[k][j][field] for k, j in keys]))
    idx = {kj: n for n, kj in enumerate(keys)}
    kj2obj = {}
    for k in {k for k, _ in keys}:
        js = [j for j, o in enumerate(d[k]) if o.get("color")]
        ix = [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot")]
        for a, b in match([S[k][i] for i in ix], [sel[k][j]["points"] for j in js]).items():
            kj2obj[(k, js[b])] = (k, ix[a])
    cur = {kj for kj, (k, i) in kj2obj.items() if S[k][i]["label"] == "hotspot"}
    out_c = sorted([kj for kj in cur if mrank[idx[kj]] > 790], key=lambda kj: r[idx[kj]])
    in_c = sorted([kj for kj in kj2obj if kj not in cur and mrank[idx[kj]] <= 1400 and d[kj[0]][kj[1]]["conf"] >= 0.65],
                  key=lambda kj: -r[idx[kj]])
    swaps = []
    for a, b in zip(out_c, in_c):
        if len(swaps) >= K or r[idx[b]] - r[idx[a]] <= margin:
            break
        swaps.append((a, b))
    ins = {b for _, b in swaps}; outs = {a for a, _ in swaps}
    li, lo = len(ins & C["lf"]), len(outs & C["lt"])
    print("%s K=%d margin=%.2f：可換出 %d、可換進 %d → 換 %d 對" % (field, K, margin, len(out_c), len(in_c), len(swaps)))
    print("  換進：已知假 %d、已知真 %d；主版本名次中位數 %d；hot_mvc 排名中位數 %.3f" % (li, len(ins & C["lt"]), np.median([mrank[idx[x]] for x in ins]) if ins else 0, np.median([r[idx[x]] for x in ins]) if ins else 0))
    print("  換出：已知假 %d、已知真 %d；主版本名次中位數 %d；hot_mvc 排名中位數 %.3f" % (len(outs & C["lf"]), lo, np.median([mrank[idx[x]] for x in outs]) if outs else 0, np.median([r[idx[x]] for x in outs]) if outs else 0))
    print("  估算公式已知部分 %+.4f（另：換出已知假 %d、換進已知真 %d 是加分方向）" % (0.00086 * (0.1 * li - 0.45 * lo), len(outs & C["lf"]), len(ins & C["lt"])))
    out = json.loads(json.dumps(S))
    for a, b in swaps:
        k, i = kj2obj[a]; o = out[k][i]; o["label"] = "solar_panel"; o.pop("reason", None)
        k, i = kj2obj[b]; o = out[k][i]
        crack = any(x["label"] == "crack" for x in out.get(k.replace("/IR/", "/EO/"), []))
        o["label"] = "hotspot"; o["reason"] = reasons["hotspot_eo_crack" if crack else "hotspot_eo_ok"]
    path = os.path.join(ROOT, "submission_TC_fg_%s_k%d.json" % (field.replace("hot_", ""), K))
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("  → %s；hotspot 總數 %d" % (os.path.basename(path), sum(1 for v in out.values() for o in v if o["label"] == "hotspot")))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("K", 30)), float(o.get("margin", 0.05)), o.get("field", "hot_mvc"))
