# -*- coding: utf-8 -*-
"""放射組學式彩色 hotspot 判斷（11/5，參考醫學影像：樣本少時手工特徵 + 梯度提升樹）。
標籤很少（排行榜反推的已知真 / 假約 500 片、有雜訊）→ 不訓練深度模型，改用可解釋的熱像特徵：
調色盤反推的溫度指標（面板內百分位、熱區面積、最大熱斑的大小 / 形狀 / 位置）、相對鄰片與整張圖的差異、面板內梯度、畫面位置。
不使用主版本名次或任何判斷者分數（否則只是重現選片）。
防偏差：已知真多在主版本名次較前 → 依名次分箱加權，讓兩類在各名次區間等重；按場景分組交叉驗證，每片面板由沒看過該場景的模型評分。
用法：python color_radiomics.py feat  → work/side_color_radiomics_feat.npz
      python color_radiomics.py cv    → 交叉驗證：已知面板 AUC、換片篩選（和隨機、既有判斷者比較）、特徵重要性
"""
import os, sys, json, collections
import numpy as np
import cv2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FEAT = os.path.join(HERE, "side_color_radiomics_feat.npz")
NAMES = ["p50", "p95", "p99", "max", "std", "hot10", "hot20", "hot30", "hot50", "blob_area", "blob_rect", "blob_cx", "blob_cy", "blob_edge", "n_blobs",
         "cold10", "grad_x", "grad_y", "z_mean_nb", "z_p99_nb", "z_std_nb", "z_mean_frame", "z_p99_frame", "rank_mean_frame", "rank_p99_frame",
         "frame_p50", "frame_range", "frame_x", "frame_y", "area_rel", "n_panels"]


def palette_lut():
    pal = np.load(os.path.join(HERE, "palette.npy")).astype(np.float32)      # 256×3（BGR）
    g = np.stack(np.meshgrid(*[np.arange(0, 256, 8, dtype=np.float32)] * 3, indexing="ij"), -1).reshape(-1, 3) + 4
    out = np.zeros(len(g), np.uint8)
    for s in range(0, len(g), 4096):
        out[s:s + 4096] = np.argmin(((g[s:s + 4096, None] - pal[None]) ** 2).sum(-1), 1)
    return out.reshape(32, 32, 32)


def panel_features(idx, mask, Mx, My, W, H):
    v = idx[mask > 0].astype(np.float32)
    if v.size < 16:
        return None
    p50, p95, p99 = np.percentile(v, [50, 95, 99]); s = v.std()
    hot = [(v > p50 + d).mean() for d in (10, 20, 30, 50)]
    ys, xs = np.where(mask > 0); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    b = ((idx > p50 + 20) & (mask > 0)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(b, 8)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, 4]))
        ar = st[k, 4] / v.size; rect = st[k, 4] / max(st[k, 2] * st[k, 3], 1)
        cx, cy = (cen[k][0] - x0) / max(x1 - x0, 1), (cen[k][1] - y0) / max(y1 - y0, 1)
        edge = min(cx, 1 - cx, cy, 1 - cy); nb = n - 1
    else:
        ar = rect = 0.0; cx = cy = .5; edge = .5; nb = 0
    gx = float(np.corrcoef(xs, idx[ys, xs])[0, 1]) if s > 0 else 0.0
    gy = float(np.corrcoef(ys, idx[ys, xs])[0, 1]) if s > 0 else 0.0
    return [p50, p95, p99, v.max(), s, *hot, ar, rect, cx, cy, edge, nb, (v < p50 - 10).mean(), gx, gy, v.mean(), Mx / W, My / H, v.size]


def extract():
    import color_pu as CP
    I = CP.base_info(); keys, by, d = I["keys"], I["by"], I["d"]
    lut = palette_lut()
    F = np.zeros((len(keys), len(NAMES)), np.float32); idxk = {kj: n for n, kj in enumerate(keys)}
    for k, js in by.items():
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        q = (img >> 3).astype(np.int64)
        idx = lut[q[..., 0], q[..., 1], q[..., 2]]; idx[img.sum(-1) < 30] = 0
        raw = []
        for j in js:
            pts = np.asarray(d[k][j]["points"], np.int32); m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [pts], 1)
            c = pts.mean(0)
            raw.append((j, panel_features(idx, m, c[0], c[1], W, H), c))
        ok = [r for r in raw if r[1] is not None]
        A = np.array([r[1] for r in ok], np.float32); C = np.array([r[2] for r in ok], np.float32)
        mean, p99, std, area = A[:, 18], A[:, 2], A[:, 4], A[:, 21]
        fmean, fstd = mean.mean(), mean.std() + 1e-6; pmean, pstd = p99.mean(), p99.std() + 1e-6
        rm = (np.argsort(np.argsort(mean)) + .5) / len(mean); rp = (np.argsort(np.argsort(p99)) + .5) / len(p99)
        allv = idx[idx > 0]; fp50, fr = np.percentile(allv, 50), np.percentile(allv, 99) - np.percentile(allv, 1)
        for n, (j, f, c) in enumerate(ok):
            nn = np.argsort(np.linalg.norm(C - c, axis=1))[1:9]
            z = lambda x: (x[n] - np.median(x[nn])) / (x[nn].std() + 1e-6)
            row = list(f[:18]) + [z(mean), z(p99), z(std), (mean[n] - fmean) / fstd, (p99[n] - pmean) / pstd, rm[n], rp[n], fp50, fr, f[19], f[20], area[n] / np.median(area), len(ok)]
            F[idxk[(k, j)]] = row
    np.savez_compressed(FEAT, F=F)
    print("特徵 %s → %s" % (F.shape, FEAT))


def scene_groups(I):
    parent = {k: k for k in I["by"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for p in json.load(open(os.path.join(HERE, "mv_pairs_color.json"))):
        if p["a"] in parent and p["b"] in parent:
            parent[find(p["a"])] = find(p["b"])
    roots = sorted({find(k) for k in parent}); r2i = {r: i for i, r in enumerate(roots)}
    return np.array([r2i[find(k)] for k, _ in I["keys"]])


def cv():
    import color_pu as CP
    from hotspot_cls import auc
    I = CP.base_info(); keys, mrank, d = I["keys"], I["mrank"], I["d"]
    F = np.load(FEAT)["F"]
    idx = {kj: n for n, kj in enumerate(keys)}
    kf = set().union(*[f for f, _ in I["groups"].values()]); kt = set().union(*[t for _, t in I["groups"].values()])
    lab = kt ^ kf
    ii = np.array([idx[x] for x in lab if x in idx]); y = np.array([keys[i] in kt for i in ii], int)
    # 依主版本名次分箱加權：每箱內兩類等重，模型學不到「名次」本身
    bins = np.digitize(mrank[ii], [300, 600, 800, 900, 1000, 1100, 1250, 1400, 2000])
    w = np.zeros(len(ii))
    for b in np.unique(bins):
        m = bins == b
        for c in (0, 1):
            mc = m & (y == c)
            if mc.sum() and (m & (y == 1 - c)).sum():
                w[mc] = 1.0 / mc.sum()
    print("已知面板 %d（真 %d、假 %d）；有效（兩類都有的名次箱）%d" % (len(ii), y.sum(), len(y) - y.sum(), (w > 0).sum()))
    g = scene_groups(I)
    uniq = np.unique(g[ii]); rng = np.random.RandomState(0); rng.shuffle(uniq); fold = {u: n % 5 for n, u in enumerate(uniq)}
    allscene = np.array([fold.get(s, 0) for s in g])
    oof = np.zeros(len(keys)); seen = np.zeros(len(keys), bool)
    imps = []
    for f_ in range(5):
        tr = (allscene[ii] != f_) & (w > 0); va = np.where(allscene == f_)[0]
        ms = []
        for sd in range(5):
            m = HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=150, min_samples_leaf=10, l2_regularization=1.0, random_state=sd)
            m.fit(F[ii[tr]], y[tr], sample_weight=w[tr] * tr.sum()); ms.append(m)
        oof[va] = np.mean([m.predict_proba(F[va])[:, 1] for m in ms], 0); seen[va] = True
        imps.append(permutation_importance(ms[0], F[ii[tr]], y[tr], n_repeats=5, random_state=0, sample_weight=w[tr] * tr.sum(), scoring="roc_auc").importances_mean)
    fields = {"radiomics": oof}
    for f_ in ("q38_avg3", "an_knn", "hot_cc", "hot_pdg"):
        fields[f_] = np.array([d[k][j][f_] for k, j in keys], float)
    fields["mix"] = I["mix"]; fields["random"] = np.random.RandomState(0).rand(len(keys))
    print("\n已知面板 AUC（名次區間內）")
    print("%-10s %-16s %-16s" % ("", "600-1400", "790-1400"))
    for n, v in fields.items():
        row = []
        for lo, hi in ((600, 1400), (790, 1400)):
            jj = [idx[x] for x in lab if x in idx and lo <= mrank[idx[x]] <= hi]
            yy = np.array([keys[i] in kt for i in jj], int); row.append("%.3f(%d/%d)" % (auc(yy, v[jj]), yy.sum(), len(yy) - yy.sum()))
        print("%-10s %-16s %-16s" % (n, *row))
    print("\n換片篩選（保護前 790、池 1,400、K=30）：")
    rnd = []
    for sd in range(20):
        sw = CP.swap_screen(I, np.random.RandomState(sd).rand(len(keys)))
        a, b = {x for _, x in sw}, {x for x, _ in sw}; rnd.append((len(sw), len(a & kf), len(a & kt), len(b & kt), len(b & kf)))
    print("%-10s 換 %4.1f 對：進假 %4.1f 進真 %4.1f；出真 %4.1f 出假 %4.1f" % (("random×20",) + tuple(np.mean(rnd, 0))))
    sw = CP.swap_screen(I, oof); a, b = {x for _, x in sw}, {x for x, _ in sw}
    net = .1 * len(a & kf) + .45 * len(a & kt) - .45 * len(b & kt) - .1 * len(b & kf)
    print("%-10s 換 %4d 對：進假 %4d 進真 %4d；出真 %4d 出假 %4d｜已知部分淨 TP %+.1f（未知 %d 片）" % ("radiomics", len(sw), len(a & kf), len(a & kt), len(b & kt), len(b & kf), net, 2 * len(sw) - len(a & (kf | kt)) - len(b & (kf | kt))))
    imp = np.mean(imps, 0)
    print("\n特徵重要性（前 12）：" + "、".join("%s %.3f" % (NAMES[i], imp[i]) for i in np.argsort(-imp)[:12]))
    json.dump({"%s|%d" % kj: round(float(v), 5) for kj, v in zip(keys, oof)}, open(os.path.join(HERE, "side_color_radiomics.json"), "w", encoding="utf-8"))


if __name__ == "__main__":
    extract() if sys.argv[1] == "feat" else cv()
