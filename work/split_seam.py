# -*- coding: utf-8 -*-
"""方法 A2：用「接縫證據」找 A 漏掉的雙片框（11/18；A 在 Public +0.0000529、solar +0.00023）。
A 的候選要有格子證據（隔壁那排同寬度內是兩片），隔壁也錯 / 沒有隔壁時就漏掉。這裡改用影像本身：
  候選：solar_panel 4 點框、矩形度 ≥ .85、面積 1.6～2.6 倍最近 6 片正常框，且某一邊 ≈ 2 倍鄰居、另一邊 ≈ 1 倍（±25%）；
  接縫：沿「2 倍那一邊」取亮度剖面，中點的峰 / 谷分數（seam_calib.py，訓練 GT 校準：EO AUC .90、灰階 .97、彩色 .97）
        ≥ max(精確度 95% 門檻, 單片面板 99 百分位) → 沿中線拆成兩半；
  兩半各用三尺寸四角模型修正 1 次，採用條件同 A（矩形度 ≥ .9、各 0.35～0.65 倍原框、彼此重疊 ≤ 10%）。
只拆 solar_panel；類別 / 理由不變。輸出 split_seam_changes.json（目視檢查用）。
用法：python split_seam.py base=submission_AB.json out=submission_A2_seam.json [kinds=EO,IRgray_close,IRgray_dense,IRcol_dense]
"""
import collections, hashlib, json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
from grid_smooth import order
from seam_calib import seam_score  # noqa: F401（同一套剖面算法）

TAGS = ("_sp", "_s192sp", "_s256sp")
CAL = {"EO": "EO", "IRgray_close": "IRgray", "IRgray_dense": "IRgray", "IRcol_dense": "IRcol"}


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def uw(q):
    q = np.asarray(q, float)
    return np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]), np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])


def main(base, out, kinds_sel):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    cal = json.load(open(os.path.join(HERE, "seam_calib.json")))
    thr = {k: max(v["thr95"], v["neg_p99"]) for k, v in cal.items()}
    print("接縫門檻", {k: round(v, 2) for k, v in thr.items()})
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    st = collections.Counter(); changes = []
    for k in sorted(S):
        kd = kinds[k]
        if kd not in kinds_sel:
            continue
        mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        objs = S[k]; P = [poly(o["points"]) for o in objs]
        sol = [i for i, o in enumerate(objs) if o["label"] == "solar_panel" and P[i].area > 0]
        good = [i for i in sol if len(objs[i]["points"]) == 4 and rectness(P[i]) >= 0.9]
        if len(good) < 4:
            continue
        GC = np.array([P[i].centroid.coords[0] for i in good])
        gray = img = None; new_objs = {}
        for i in sol:
            if len(objs[i]["points"]) != 4 or rectness(P[i]) < 0.85:
                continue
            c = np.array(P[i].centroid.coords[0])
            nb = [good[x] for x in np.argsort(((GC - c) ** 2).sum(1)) if good[x] != i][:6]
            r = P[i].area / float(np.median([P[x].area for x in nb]))
            if not 1.6 <= r <= 2.6:
                continue
            D = order(objs[i]["points"])
            lu, lw = uw(D)
            nu, nw = np.median([uw(order(objs[x]["points"])) for x in nb], 0)
            ax = None
            if abs(lu / (2 * nu) - 1) < 0.25 and abs(lw / nw - 1) < 0.25:
                ax = "u"
            elif abs(lw / (2 * nw) - 1) < 0.25 and abs(lu / nu - 1) < 0.25:
                ax = "w"
            if ax is None:
                st["size pattern not double"] += 1; continue
            st["candidates"] += 1
            if gray is None:
                gray = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            TL, TR, BR, BL = D
            # 沿「2 倍那一邊」取剖面（和 seam_calib 同算法；校準時 2 倍那一邊就是長邊）
            Qs = np.array([TL, TR, BR, BL]) if ax == "u" else np.array([TL, BL, BR, TR])
            sc = _axis_score(gray, Qs)
            if sc < thr[CAL[kd]]:
                st["seam below threshold"] += 1; continue
            if ax == "u":
                mt, mb = (TL + TR) / 2, (BL + BR) / 2
                halves = [np.array([TL, mt, mb, BL]), np.array([mt, TR, BR, mb])]
            else:
                ml, mr = (TL + BL) / 2, (TR + BR) / 2
                halves = [np.array([TL, TR, mr, ml]), np.array([ml, mr, BR, BL])]
            if img is None:
                img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            ref = []
            for h in halves:
                rs = [Q.refine(n, img, [h.tolist()], iters=1)[0] for n in nets[mod]]
                ref.append(order(sum(rs) / len(rs)))
            g = [poly(x.tolist()) for x in ref]
            A = P[i].area
            ok = all(rectness(x) >= 0.9 and 0.35 * A <= x.area <= 0.65 * A for x in g) and \
                g[0].intersection(g[1]).area <= 0.1 * min(g[0].area, g[1].area)
            if not ok:
                st["refined halves rejected"] += 1; continue
            B = box(0, 0, W, H)
            new_objs[i] = ([[[round(float(x), 2), round(float(y), 2)] for x, y in list(gg.intersection(B).exterior.coords)[:-1]] for gg in g],
                           round(sc, 2), round(r, 2))
            st["split " + kd] += 1
        if new_objs:
            res = [dict(o, points=new_objs[i][0][0]) if i in new_objs else o for i, o in enumerate(objs)]
            for i in sorted(new_objs):
                res.append({"label": "solar_panel", "points": new_objs[i][0][1]})
            S[k] = res
            changes.append(dict(key=k, kind=kd, split=sorted(new_objs), old=[objs[i]["points"] for i in sorted(new_objs)],
                                new=[new_objs[i][0] for i in sorted(new_objs)], seam=[new_objs[i][1] for i in sorted(new_objs)],
                                ratio=[new_objs[i][2] for i in sorted(new_objs)]))
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "split_seam_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "images", len(changes), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


def _axis_score(gray, Qs):
    """「2 倍那一邊」比另一邊短時（面板長寬比 > 2），seam_score 會改沿另一邊取剖面 → 這裡固定沿 Qs[0]→Qs[1] 取。"""
    from seam_calib import profile
    TL, TR, BR, BL = [np.asarray(p, np.float32) for p in Qs]
    n, m = 64, 24
    t = (np.arange(n) + 0.5) / n
    s = (np.arange(m) + 0.5) / m * 0.8 + 0.1
    A = TL[None, None] + (TR - TL)[None, None] * t[:, None, None] + (BL - TL)[None, None] * s[None, :, None]
    p = cv2.remap(gray, A[..., 0].astype(np.float32), A[..., 1].astype(np.float32), cv2.INTER_LINEAR).mean(1)
    c = n // 2; w = max(1, int(round(0.04 * n)))
    core = p[c - w: c + w + 1]; ref = np.median(p[n // 4: 3 * n // 4]); sd = p[n // 10: 9 * n // 10].std() + 1e-3
    return float(max(core.max() - ref, ref - core.min()) / sd)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "submission_AB.json"), o["out"],
         set(o.get("kinds", "EO,IRgray_close,IRgray_dense,IRcol_dense").split(",")))
