# -*- coding: utf-8 -*-
"""方向修正分數補選灰階 hotspot（10/28，規則在看候選前訂好）。
side_hot_gbest8o.json（orient_rescore.py）：被影像邊緣截掉、切圖被轉 90° 的灰階面板，用同圖面板方向轉正後重新評分。
規則：目前是 solar_panel、修正後分數 ≥ thr（預設 0.5）→ 改成 hotspot（只加不減）。
理由：strip_feat 規則（strip ≥ 1.0 且 uni ≥ 0.85）成立 → 二極體句；EO 有 crack → 破裂句；其他 → 隱裂句。
基礎 = FINAL_submission_fg_strip.json（Public 0.8821735）。外框不動。
用法：python orient_add.py [thr=0.5] [groups=close] [out=submission_TC_fg_strip_or.json]
"""
import json, os, sys, hashlib
import numpy as np
from p790_quota import match
import strip_feat as F
from text_strip import DIODE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "FINAL_submission_fg_strip.json")


def main(thr, groups, out):
    R = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    side = json.load(open(os.path.join(HERE, "side_hot_gbest8o.json"), encoding="utf-8"))["values"]
    S = json.load(open(BASE, encoding="utf-8"))
    cand = {}
    for k, j, a, b, fl in side:
        if b >= thr:
            cand.setdefault(k, []).append((j, a, b))
    added = []
    for k, L in sorted(cand.items()):
        js = [j for j, o in enumerate(d[k]) if "hot" in o]
        ix = [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot")]
        grp = "dense" if len(ix) >= 60 else "close"
        if grp not in groups:
            continue
        m = {js[b]: ix[a] for a, b in match([S[k][i] for i in ix], [d[k][j]["points"] for j in js]).items()}
        g = F.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        sc = F.image_scale(g, [S[k][i]["points"] for i in ix]); ax = F.axis_of([S[k][i]["points"] for i in ix])
        eo = any(o["label"] == "crack" for o in S.get(k.replace("/IR/", "/EO/"), []))
        for j, a, b in L:
            i = m.get(j)
            if i is None or S[k][i]["label"] != "solar_panel":
                continue
            _, u, st, _ = F.feats(g, S[k][i]["points"], sc, ax)
            kind = "diode" if (st >= 1.0 and u >= 0.85) else ("break" if eo else "micro")
            S[k][i]["label"] = "hotspot"
            S[k][i]["reason"] = DIODE if kind == "diode" else R["hotspot_eo_crack" if eo else "hotspot_eo_ok"]
            added.append((k.split("/")[-1][:-4], i, j, a, b, round(st, 2), kind, grp))
    B = json.load(open(BASE, encoding="utf-8"))
    for k in B:                                                  # 格式檢查：只有被加的物件改變
        assert len(B[k]) == len(S[k])
        for x, y in zip(B[k], S[k]):
            assert x["points"] == y["points"]
            if y["label"] in ("hotspot", "crack"):
                assert (y.get("reason") or "").strip()
    nh = lambda X: sum(1 for v in X.values() for o in v if o["label"] == "hotspot")
    assert nh(S) == nh(B) + len(added)
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest().upper()
    print("補選 %d 片（修正後分數 ≥ %.2f，%s）：" % (len(added), thr, "+".join(groups)))
    for r in added:
        print("   %s o%d (j%d) 原 %.3f → 修正 %.3f strip %.2f → %s句 [%s]" % r)
    print("→ %s；hotspot %d → %d；SHA-256 %s…%s" % (out, nh(B), nh(S), sha[:8], sha[-4:]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(float(o.get("thr", 0.5)), tuple(o.get("groups", "close").split(",")), o.get("out", "submission_TC_fg_strip_or.json"))
