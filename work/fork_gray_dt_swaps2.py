# -*- coding: utf-8 -*-
"""fork（11/27 晚）：灰階近拍 GDT 修正版。規則同 work/gray_dt_swaps.py（主線），兩個改動：
  1. **gbest8 改用方向修正後的分數**（side_hot_gbest8o.json，10/28 orient_rescore.py）：preds_test_tta.json 的 hot_gbest8 是修正前的，
     影像邊緣截掉、被轉 90° 的面板分數系統性偏低（test_683 j2 0.18 → 0.99）。10/28 strip_or 依修正分數加入的面板排行榜證實全真，
     原 GDT 把其中 6 片換掉（test_147 j7、205 j7、331 j6、438 j22、577 j1、683 j2）。
  2. dt 可選：peak（現行 dt_peak = (p98 − Gn)/(Gn − G0)）、max / p998（峰值 ÷ 整張圖可見動態範圍 G99.5 − G0；fork_gdt_val.py 近拍 fold 1 F1 .954 → .98）。
用法：python fork_gray_dt_swaps2.py base=<提交檔> out=<輸出> [dt=peak|max|p998] [w=0.25] [cap=2]
"""
import collections, hashlib, json, os, sys
import numpy as np
import gray_dt_swaps as G
import fork_gray_dt_swaps as FR
from p790_quota import match
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(base, out, dtk="peak", w=0.25, cap=2):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    R = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    corr = {(v[0], v[1]): v[3] for v in json.load(open(os.path.join(HERE, "side_hot_gbest8o.json"), encoding="utf-8"))["values"]}
    if dtk != "peak":
        FR._Q[0] = FR.PEAK[dtk]
    dtf = G.dt_boxes if dtk == "peak" else FR.dt_boxes_range
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    eoc = {k for k in S if "/IR/" in k and any(o["label"] == "crack" for o in S.get(k.replace("/IR/", "/EO/"), []))}
    rows, ncorr = [], 0
    for k in sorted(S):
        if K.get(k) != "IRgray_close" or k in eoc:
            continue
        ix = [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot")]
        if len(ix) >= 60:
            continue
        js = [j for j, o in enumerate(d[k]) if "hot_gbest8" in o]
        dts = dtf(os.path.join(ROOT, "9_30_test_set", *k.split("/")), [S[k][i]["points"] for i in ix])
        for a, b in match([S[k][i] for i in ix], [d[k][j]["points"] for j in js]).items():
            g8 = corr.get((k, js[b]), d[k][js[b]]["hot_gbest8"]); ncorr += (k, js[b]) in corr
            rows.append((k, ix[a], g8, float(dts[a])))
    g8 = pct_rank(np.array([r[2] for r in rows])); dt = pct_rank(np.array([r[3] for r in rows]))
    sc = (1 - w) * g8 + w * dt
    cur = {(r[0], r[1]) for r in rows if S[r[0]][r[1]]["label"] == "hotspot"}
    n = len(cur); chosen, per = set(), collections.Counter()
    for t in np.argsort(-sc, kind="stable"):
        if len(chosen) >= n:
            break
        r = rows[t]
        if per[r[0]] >= cap:
            continue
        chosen.add((r[0], r[1])); per[r[0]] += 1
    ins, outs = chosen - cur, cur - chosen
    X = json.loads(json.dumps(S))
    for k, i in outs:
        X[k][i] = {"label": "solar_panel", "points": X[k][i]["points"]}
    for k, i in ins:
        X[k][i] = {"label": "hotspot", "points": X[k][i]["points"], "reason": R["hotspot_eo_ok"]}
    json.dump(X, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False)
    rs = collections.Counter(S[k][i].get("reason", "")[:12] for k, i in outs)
    print("dt=%s：近拍候選 %d 片（方向修正分數 %d 片）、名額 %d → 換進 %d / 換出 %d（換出原句 %s）→ %s（SHA-256 %s）" % (
        dtk, len(rows), ncorr, n, len(ins), len(outs), dict(rs), out, hashlib.sha256(open(os.path.join(ROOT, out), "rb").read()).hexdigest().upper()))
    print("  換進：", sorted((k.split("/")[-1], i) for k, i in ins))
    print("  換出：", sorted((k.split("/")[-1], i) for k, i in outs))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], o.get("dt", "peak"), float(o.get("w", 0.25)), int(o.get("cap", 2)))
