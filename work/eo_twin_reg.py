# -*- coding: utf-8 -*-
"""彩色 IR ↔ 同編號 EO 彩照的對齊（11/26；彩色 hotspot 新資訊來源的第一步）。
做法（不看答案）：用最終檔兩邊的面板框中心點，搜尋相似變換 EO = s·R·IR + t（R ∈ {0°, 180°}，s 掃 1.8～3.0），
平移用所有 (IR 面板, EO 面板) 配對投票取峰值；分數 = IR 面板中心落在某個 EO 面板框內、且面積比合理的數量。
輸出 work/eo_twin_reg.json：{IR 影像: {s, rot, tx, ty, match, n_ir, n_eo, alt}}（alt = 次佳平移的分數，用來看格子歧義）。
用法：python eo_twin_reg.py [base=FINAL_submission_AUTO_OBBT_EOP_FF26.json]
"""
import json, os, sys
import numpy as np
from shapely.geometry import Polygon, Point

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def cents(objs):
    P = [Polygon(o["points"]) for o in objs if o["label"] == "solar_panel"]
    P = [p if p.is_valid else p.buffer(0) for p in P]
    return P, np.array([[p.centroid.x, p.centroid.y] for p in P]), np.array([p.area for p in P])


def fit(Pi, Ci, Ai, Pe, Ce, Ae, W=640, H=512):
    best = []
    mi, me = np.median(np.sqrt(Ai)), np.median(np.sqrt(Ae))
    s0 = me / mi
    for rot in (0, 180):
        for s in np.arange(max(1.6, s0 * 0.8), s0 * 1.2, 0.01):
            X = Ci.copy()
            if rot == 180:
                X = np.stack([W - X[:, 0], H - X[:, 1]], 1)
            X = X * s
            T = (Ce[None, :, :] - X[:, None, :]).reshape(-1, 2)
            q = 0.25 * me                                  # 投票格大小
            k = np.round(T / q).astype(int)
            u, c = np.unique(k, axis=0, return_counts=True)
            for idx in np.argsort(-c)[:3]:
                t = u[idx] * q
                d = np.linalg.norm(X[:, None, :] + t - Ce[None], axis=2)
                m = (d.min(1) < 0.3 * me).sum()
                best.append((m, s, rot, t[0], t[1]))
    best.sort(key=lambda r: -r[0])
    return best


def refine(r, Ci, Ce, me, W=640, H=512):
    m, s, rot, tx, ty = r
    X = Ci.copy()
    if rot == 180:
        X = np.stack([W - X[:, 0], H - X[:, 1]], 1)
    for _ in range(5):                                     # 最小平方修正 s、t（只用配對成功的點）
        Y = X * s + [tx, ty]
        d = np.linalg.norm(Y[:, None] - Ce[None], axis=2); j = d.argmin(1); ok = d.min(1) < 0.3 * me
        if ok.sum() < 3:
            break
        A = np.c_[X[ok], np.ones(ok.sum())]
        sx = np.linalg.lstsq(np.c_[X[ok][:, 0], np.ones(ok.sum())], Ce[j[ok], 0], rcond=None)[0]
        sy = np.linalg.lstsq(np.c_[X[ok][:, 1], np.ones(ok.sum())], Ce[j[ok], 1], rcond=None)[0]
        s = (sx[0] + sy[0]) / 2; tx = sx[1] + (sx[0] - s) * X[ok][:, 0].mean(); ty = sy[1] + (sy[0] - s) * X[ok][:, 1].mean()
    Y = X * s + [tx, ty]
    d = np.linalg.norm(Y[:, None] - Ce[None], axis=2)
    res = d.min(1)[d.min(1) < 0.3 * me]
    return dict(match=int((d.min(1) < 0.3 * me).sum()), s=float(s), rot=rot, tx=float(tx), ty=float(ty), resid=float(np.median(res) / me) if len(res) else None)


def main(base="FINAL_submission_AUTO_OBBT_EOP_FF26.json"):
    F = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    out = {}
    for k in sorted(K):
        if K[k] != "IRcol_dense":
            continue
        ke = k.replace("/IR/", "/EO/")
        Pi, Ci, Ai = cents(F[k]); Pe, Ce, Ae = cents(F.get(ke, []))
        if len(Ci) < 3 or len(Ce) < 3:
            out[k] = None; continue
        me = np.median(np.sqrt(Ae))
        B = fit(Pi, Ci, Ai, Pe, Ce, Ae)
        r = refine(B[0], Ci, Ce, me)
        alt = [b for b in B if abs(b[3] - B[0][3]) > 0.5 * me or abs(b[4] - B[0][4]) > 0.5 * me or b[2] != B[0][2]]
        r.update(n_ir=len(Ci), n_eo=len(Ce), alt=int(alt[0][0]) if alt else 0, alt_t=[float(alt[0][3]), float(alt[0][4]), alt[0][2]] if alt else None)
        out[k] = r
    json.dump(out, open(os.path.join(HERE, "eo_twin_reg.json"), "w"), indent=0)
    v = [r for r in out.values() if r]
    s = np.array([r["s"] for r in v]); rot = np.array([r["rot"] for r in v])
    fr = np.array([r["match"] / r["n_ir"] for r in v]); amb = np.array([r["alt"] / max(r["match"], 1) for r in v])
    print("影像 %d；s 中位 %.3f（IQR %.3f–%.3f）；rot 180 的 %d 張；配對比例中位 %.2f；次佳/最佳 ≥ 0.9 的 %d 張" % (
        len(v), np.median(s), *np.percentile(s, [25, 75]), (rot == 180).sum(), np.median(fr), (amb >= 0.9).sum()))
    tx = np.array([r["tx"] for r in v]); ty = np.array([r["ty"] for r in v])
    print("tx 中位 %.0f（IQR %.0f–%.0f）；ty 中位 %.0f（IQR %.0f–%.0f）" % (np.median(tx), *np.percentile(tx, [25, 75]), np.median(ty), *np.percentile(ty, [25, 75])))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_AUTO_OBBT_EOP_FF26.json"))
