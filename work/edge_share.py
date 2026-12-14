# -*- coding: utf-8 -*-
"""相鄰面板「共用邊」假設（11/17，使用者要求突破）。和 grid_smooth（整列 / 整行共線，GT 不共線 → 失敗）不同：
這裡只看兩片相鄰面板相對的那兩條邊：GT 是否幾乎貼在一起（縫隙 ≈ 常數）？預測的縫隙是否比 GT 亂？
變體：對每一對相鄰預測面板，相對兩邊的四個角點往「兩邊中線 ± 該影像 GT 式的半縫隙」移動 λ 倍（只在 |縫隙| < 4 px 時）。
留出圖、三尺寸學生（看過的場地）與 _spxG02（沒看過 G02，誤差大很多，像彩色的新場地）。
用法：python edge_share.py
"""
import collections, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import quad_refine as Q
import official_metric as M
from geom_fg_refine_val import poly_v2, THR, load_gt
from build_fg_refined_submission import short_side
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
from ovfix_val import fg
from grid_smooth import order, rect_ok, f1


def pairs_of(Qs):
    """Qs: (n,4,2) TL,TR,BR,BL。回傳 [(a, b, 'R'|'D')]：b 是 a 的右鄰 / 下鄰。"""
    C = Qs.mean(1)
    W = np.linalg.norm(Qs[:, 1] - Qs[:, 0], axis=1); H = np.linalg.norm(Qs[:, 3] - Qs[:, 0], axis=1)
    U = (Qs[:, 1] - Qs[:, 0]) / W[:, None]; V = (Qs[:, 3] - Qs[:, 0]) / H[:, None]
    out = []
    for a in range(len(Qs)):
        d = C - C[a]; pu, pv = (d * U[a]).sum(1), (d * V[a]).sum(1)
        for b in np.where((pu > .7 * W[a]) & (pu < 1.4 * W[a]) & (np.abs(pv) < .35 * H[a]))[0]:
            out.append((a, int(b), "R"))
        for b in np.where((pv > .7 * H[a]) & (pv < 1.4 * H[a]) & (np.abs(pu) < .35 * W[a]))[0]:
            out.append((a, int(b), "D"))
    return out


# 相對兩邊的角點：右鄰 → a 的 TR,BR 對 b 的 TL,BL；下鄰 → a 的 BL,BR 對 b 的 TL,TR
FACE = {"R": ((1, 0), (2, 3)), "D": ((3, 0), (2, 1))}


def gaps(Qs, prs):
    """每一對的縫隙（a 的邊到 b 的邊沿 a 的法線方向的平均距離，正 = 有縫、負 = 重疊）。"""
    g = []
    for a, b, t in prs:
        U = (Qs[a, 1] - Qs[a, 0]); U /= np.linalg.norm(U); V = (Qs[a, 3] - Qs[a, 0]); V /= np.linalg.norm(V)
        n = U if t == "R" else V
        g.append(np.mean([np.dot(Qs[b, cb] - Qs[a, ca], n) for ca, cb in FACE[t]]))
    return np.array(g)


def share(polys, lam, gap_target, tol=4.0):
    idx = [i for i, p in enumerate(polys) if len(p) == 4 and rect_ok(p)]
    out = [np.asarray(p, float).copy() for p in polys]
    if len(idx) < 2:
        return [p.tolist() for p in out]
    Qs = np.array([order(polys[i]) for i in idx]); new = Qs.copy()
    for a, b, t in pairs_of(Qs):
        U = (Qs[a, 1] - Qs[a, 0]); U /= np.linalg.norm(U); V = (Qs[a, 3] - Qs[a, 0]); V /= np.linalg.norm(V)
        n = U if t == "R" else V
        for ca, cb in FACE[t]:
            gp = np.dot(Qs[b, cb] - Qs[a, ca], n)
            if abs(gp) > tol:
                continue
            delta = (gp - gap_target) / 2 * lam           # 兩邊各往中間移一半
            new[a, ca] += n * delta; new[b, cb] -= n * delta
    for k, i in enumerate(idx):
        out[i] = new[k]
    return [p.tolist() for p in out]


def main():
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.groups()
    setups = [("EO", ("_sp", "_s192sp", "_s256sp"), None), ("IR", ("_sp", "_s192sp", "_s256sp"), None), ("IR", ("_spxG02",), "G02")]
    for mod, tags, only in setups:
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        nets = [Q.load_net(mod, t) for t in tags]
        acc = collections.defaultdict(lambda: np.zeros(4)); gG = collections.defaultdict(list); gP = collections.defaultdict(list)
        items = []
        for (m, i), objs in sorted(raw.items()):
            if m != mod or (only and grp.get(i) != only):
                continue
            o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
            o0 = [o for o in o0 if o["points"]]
            if not o0:
                continue
            img = Q.imread(os.path.join(Q.TRAIN, mod, "image", i + ".jpg"))
            f = fg(img, o0, mod); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
            f, _ = merge_image(f, W, H); f, _ = fix_image(f)
            kind = "EO" if mod == "EO" else ("IR_dense" if short_side(o0) < 40 else "IR_close")
            base = [o["points"] for o in f]
            refs = [Q.refine(n, img, base, iters=1) for n in nets]
            pol = [(sum(r[k] for r in refs) / len(refs)).tolist() for k in range(len(base))]
            Graw = load_gt(mod, i)
            Gq = np.array([order(g) for g in Graw if len(g) == 4])
            if len(Gq) >= 2:
                gG[kind] += list(gaps(Gq, pairs_of(Gq)))
            Pq = np.array([order(p) for p in pol if len(p) == 4 and rect_ok(p)])
            if len(Pq) >= 2:
                gP[kind] += list(gaps(Pq, pairs_of(Pq)))
            items.append((kind, pol, [M.to_poly(g) for g in Graw]))
        name = "%s %s%s" % (mod, "+".join(tags), (" unseen " + only) if only else "")
        print("=" * 10, name)
        tgt = {}
        for kind in sorted(gG):
            g = np.array(gG[kind]); p = np.array(gP[kind]); g4 = g[np.abs(g) < 4]; p4 = p[np.abs(p) < 4]
            tgt[kind] = float(np.median(g4)) if len(g4) else 0.0
            print("  %-8s GT 縫隙 n %d 中位 %+.2f IQR %.2f 標準差 %.2f | 預測 n %d 中位 %+.2f IQR %.2f 標準差 %.2f" % (
                kind, len(g4), np.median(g4), np.subtract(*np.percentile(g4, [75, 25])), g4.std(),
                len(p4), np.median(p4), np.subtract(*np.percentile(p4, [75, 25])), p4.std()))
        for kind, pol, G in items:
            V = {"orig": pol}
            for lam in (0.5, 1.0):
                V["share%.1f" % lam] = share(pol, lam, tgt.get(kind, 0.0))
                V["share%.1f_gap0" % lam] = share(pol, lam, 0.0)
            for nm, pl in V.items():
                r, s = M.tiou_image([M.to_poly(p) for p in pl], G)
                acc[(kind, nm)] += [r, s, len(G), len(pl)]
        for kind in sorted({k for k, _ in acc}):
            b0 = f1(acc[(kind, "orig")])
            print("  %-8s orig %.5f  " % (kind, b0) + "  ".join("%s %+.5f" % (nm, f1(acc[(kind, nm)]) - b0)
                                                         for nm in ("share0.5", "share1.0", "share0.5_gap0", "share1.0_gap0")), flush=True)


if __name__ == "__main__":
    main()
