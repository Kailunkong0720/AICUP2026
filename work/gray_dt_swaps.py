# -*- coding: utf-8 -*-
"""灰階近拍 hotspot：名額不變、組內用「0.75 × 現行 gbest8 + 0.25 × 相對溫差 dt_peak」（皆為組內名次）重選（11/27）。
離線三場地（dt_gray_val.py，各 fold 用 OOF 模型）：近拍 fold 1（G04）F1 .931 → .954、fold 2（G01/G03/G09/G08）.515 → .712，
密集 fold 0 .951 → .650（變差）→ 只用在灰階近拍（< 60 片面板），密集圖完全不動。
規則同 mvc_gray_swaps.py：EO 有 crack 的圖不動；近拍名額 = 目前近拍（非 EO-crack 圖）hotspot 數；每圖最多 cap 個；
換出的改回 solar_panel；換進的用通用句 hotspot_eo_ok（原有 hotspot 的句子不動）。
dt_peak 直接用提交檔的面板框計算（同 dt_feats.py：(98% − 同圖面板中位數的中位數) / (正常面板 − 非黑 1%)）。
用法：python gray_dt_swaps.py base=<提交檔> out=<輸出> [w=0.25] [cap=2]
"""
import collections, hashlib, json, os, sys
import numpy as np
import cv2
from p790_quota import match
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def dt_boxes(path, polys):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    G = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); nb = img.astype(np.int32).sum(2) >= 30
    g0 = float(np.percentile(G[nb], 1)) if nb.any() else 0.0
    med, p98 = [], []
    for p in polys:
        m = np.zeros(G.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(p)).astype(np.int32)], 1)
        v = G[m.astype(bool)]
        med.append(np.median(v) if v.size else np.nan); p98.append(np.percentile(v, 98) if v.size else np.nan)
    med, p98 = np.array(med), np.array(p98); gn = np.nanmedian(med); den = max(gn - g0, 5.0)
    return np.nan_to_num((p98 - gn) / den, nan=-9)


def main(base, out, w=0.25, cap=2):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    R = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    eoc = {k for k in S if "/IR/" in k and any(o["label"] == "crack" for o in S.get(k.replace("/IR/", "/EO/"), []))}
    rows = []                                    # (k, 物件索引, gbest8, dt)
    for k in sorted(S):
        if K.get(k) != "IRgray_close" or k in eoc:
            continue
        ix = [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot")]
        if len(ix) >= 60:
            continue
        js = [j for j, o in enumerate(d[k]) if "hot_gbest8" in o]
        dts = dt_boxes(os.path.join(ROOT, "9_30_test_set", *k.split("/")), [S[k][i]["points"] for i in ix])
        for a, b in match([S[k][i] for i in ix], [d[k][j]["points"] for j in js]).items():
            rows.append((k, ix[a], d[k][js[b]]["hot_gbest8"], float(dts[a])))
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
    print("近拍候選 %d 片（%d 張圖）、名額 %d → 換進 %d / 換出 %d（換出原句 %s）→ %s（SHA-256 %s）" % (
        len(rows), len({r[0] for r in rows}), n, len(ins), len(outs), dict(rs), out,
        hashlib.sha256(open(os.path.join(ROOT, out), "rb").read()).hexdigest().upper()))
    print("換進：", sorted((k.split("/")[-1], i) for k, i in ins))
    print("換出：", sorted((k.split("/")[-1], i) for k, i in outs))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], float(o.get("w", 0.25)), int(o.get("cap", 2)))
