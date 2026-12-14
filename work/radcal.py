# -*- coding: utf-8 -*-
"""彩色熱像跨畫面「輻射刻度校正」（11/27；全景拼接增益補償 Brown & Lowe IJCV 2007、熱像正射拼接輻射校正的做法）。
問題：彩色測試圖各自自動拉滿色階，同一溫度在不同圖是不同色階值；dt_peak 假設「正常面板 − 最冷處」溫差各圖相同，只是粗略校正。
做法（不看答案）：
  1. 每對重疊影像（mv_pairs_color.json 的單應矩陣 H：a → b），把 b 的色階圖（normalize_ir 灰階）投到 a 的座標，
     在兩邊都不是塗黑背景的像素上做穩健線性擬合 G_b ≈ α·G_a + β（先模糊 σ=1.5 抵抗對位誤差；依 G_a 分 40 個分位箱取 G_b 中位數，再對箱中位數做最小平方）。
  2. 每張圖未知刻度 T = s_i·G + o_i：log s_a − log s_b = log α_ab，o_a − o_b = s_b·β_ab（先解增益、再解偏移；每個連通分量固定一張為基準）。
  3. 每片面板：ΔT_cal = s_i ·（98% 色階 − 同圖正常面板色階）；沒有重疊的影像退回 dt_peak 的刻度 1 / (G_n − G_0)。
     各連通分量再除以「分量內 s_i·(G_n − G_0) 的中位數」，讓不同分量的單位大致可比。
輸出 work/radcal.json（每張圖 s、o、分量、擬合品質）、work/dt_cal_scores.json（{影像: {面板序號: ΔT_cal}}，面板 = preds_test_selTC_consq_best 的彩色面板，同 dt_feats）
用法：python radcal.py
"""
import collections, json, os, sys
import numpy as np
import cv2
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def load(k):
    img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
    G = cv2.cvtColor(normalize_ir(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return G, img.astype(np.int32).sum(2) >= 30


def pair_fit(Ga, Ma, Gb, Mb, H):
    h, w = Ga.shape
    Gbw = cv2.warpPerspective(Gb, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=-1)
    Mbw = cv2.warpPerspective(Mb.astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0) > 0
    A = cv2.GaussianBlur(Ga, (0, 0), 1.5); B = cv2.GaussianBlur(Gbw, (0, 0), 1.5)
    m = Ma & Mbw & (Gbw >= 0)
    m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0       # 避開塗黑邊界附近
    if m.sum() < 2000:
        return None
    a, b = A[m], B[m]
    q = np.quantile(a, np.linspace(0.02, 0.98, 41))
    xs, ys = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        s = (a >= lo) & (a < hi)
        if s.sum() >= 30:
            xs.append(np.median(a[s])); ys.append(np.median(b[s]))
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) < 10 or xs.max() - xs.min() < 20:
        return None
    al, be = np.polyfit(xs, ys, 1)
    res = float(np.median(np.abs(ys - (al * xs + be))))
    return float(al), float(be), res, int(m.sum()), float(xs.max() - xs.min())


def main():
    import syn_eval as SE
    C_, d, keys, sel, by, KT, KF = SE.known()
    imgs = sorted(by)
    cache = {}
    def get(k):
        if k not in cache:
            cache[k] = load(k)
        return cache[k]
    fits = []
    for pr in json.load(open(os.path.join(HERE, "mv_pairs_color.json"), encoding="utf-8")):
        a, b = pr["a"], pr["b"]
        if a not in by or b not in by:
            continue
        (Ga, Ma), (Gb, Mb) = get(a), get(b)
        r = pair_fit(Ga, Ma, Gb, Mb, np.array(pr["H"], np.float64))
        if r and 0.3 < r[0] < 3.0 and r[2] < 8:
            fits.append((a, b) + r)
    print("影像配對 %d 組可用（共 %d 組）；α 中位 %.3f（10–90%% %.3f–%.3f）；殘差中位 %.2f 色階" % (
        len(fits), len(json.load(open(os.path.join(HERE, "mv_pairs_color.json")))), np.median([f[2] for f in fits]),
        *np.percentile([f[2] for f in fits], [10, 90]), np.median([f[4] for f in fits])), flush=True)
    # 連通分量
    par = {k: k for k in imgs}
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for f in fits:
        par[find(f[0])] = find(f[1])
    comp = collections.defaultdict(list)
    for k in imgs:
        comp[find(k)].append(k)
    sizes = sorted((len(v) for v in comp.values()), reverse=True)
    print("連通分量 %d 個；大小 %s；有重疊的影像 %d / %d" % (len(comp), sizes[:12], sum(s for s in sizes if s > 1), len(imgs)), flush=True)
    # 解增益（log s）與偏移
    idx = {k: n for n, k in enumerate(imgs)}
    n = len(imgs)
    rows, rhs, wts = [], [], []
    for a, b, al, be, res, npx, span in fits:
        r = np.zeros(n); r[idx[a]] = 1; r[idx[b]] = -1; rows.append(r); rhs.append(np.log(al)); wts.append(np.sqrt(min(npx, 20000) / 20000))
    for c, v in comp.items():                      # 每個分量固定一張基準：log s = 0（弱約束全部 → 也穩定）
        r = np.zeros(n); r[idx[v[0]]] = 1; rows.append(r); rhs.append(0.0); wts.append(10.0)
    for k in imgs:
        r = np.zeros(n); r[idx[k]] = 1; rows.append(r); rhs.append(0.0); wts.append(0.05)
    A = np.array(rows) * np.array(wts)[:, None]; y = np.array(rhs) * np.array(wts)
    logs = np.linalg.lstsq(A, y, rcond=None)[0]; s = np.exp(logs)
    rows, rhs, wts = [], [], []
    for a, b, al, be, res, npx, span in fits:
        r = np.zeros(n); r[idx[a]] = 1; r[idx[b]] = -1; rows.append(r); rhs.append(s[idx[b]] * be); wts.append(1.0)
    for c, v in comp.items():
        r = np.zeros(n); r[idx[v[0]]] = 1; rows.append(r); rhs.append(0.0); wts.append(10.0)
    for k in imgs:
        r = np.zeros(n); r[idx[k]] = 1; rows.append(r); rhs.append(0.0); wts.append(0.01)
    A = np.array(rows) * np.array(wts)[:, None]; y = np.array(rhs) * np.array(wts)
    off = np.linalg.lstsq(A, y, rcond=None)[0]
    # 每片面板的 ΔT_cal
    dtf = json.load(open(os.path.join(HERE, "dt_feats.json")))
    out, info = {}, {}
    per_img = {}
    for k in imgs:
        G, M = get(k)
        g0 = float(np.percentile(G[M], 1)) if M.any() else 0.0
        meds, p98s = [], []
        for j in by[k]:
            mk = np.zeros(G.shape, np.uint8); cv2.fillPoly(mk, [np.round(np.array(sel[k][j]["points"])).astype(np.int32)], 1)
            v = G[mk.astype(bool)]
            meds.append(np.median(v) if v.size else np.nan); p98s.append(np.percentile(v, 98) if v.size else np.nan)
        gn = float(np.nanmedian(meds))
        per_img[k] = (gn, g0, np.array(p98s))
    # 分量單位：分量內 s_i·(G_n − G_0) 的中位數；單張無重疊的影像 = s·(G_n − G_0) 自己（等同 dt_peak）
    unit = {}
    for c, v in comp.items():
        u = np.median([s[idx[k]] * max(per_img[k][0] - per_img[k][1], 5.0) for k in v]); unit[c] = u
    for k in imgs:
        gn, g0, p98 = per_img[k]; c = find(k); si = s[idx[k]]
        dT = si * (p98 - gn) / unit[c]
        out[k] = {str(j): round(float(np.nan_to_num(v, nan=-9)), 4) for j, v in zip(by[k], dT)}
        info[k] = dict(s=round(float(si), 4), o=round(float(off[idx[k]]), 2), comp=c, comp_size=len(comp[c]),
                       Tn=round(float(si * gn + off[idx[k]]), 2), gn=round(gn, 1), g0=round(g0, 1))
    json.dump(info, open(os.path.join(HERE, "radcal.json"), "w"), indent=0)
    json.dump(out, open(os.path.join(HERE, "dt_cal_scores.json"), "w"))
    # 檢查：分量內正常面板溫度 Tn 應該接近（同一趟飛行）；s 和 dt 的刻度 1/(G_n−G_0) 的相關
    for c, v in sorted(comp.items(), key=lambda t: -len(t[1]))[:6]:
        tn = [info[k]["Tn"] for k in v]; gn = [info[k]["gn"] for k in v]
        sc = [info[k]["s"] for k in v]; inv = [1 / max(per_img[k][0] - per_img[k][1], 5) for k in v]
        print("分量 %-28s 影像 %3d：校正後正常面板 Tn 標準差 %.1f（未校正 G_n 標準差 %.1f）；s 與 1/(G_n−G_0) 相關 %.2f" % (
            c[-12:], len(v), np.std(tn), np.std(gn), np.corrcoef(sc, inv)[0, 1] if len(v) > 2 else float("nan")))
    a = np.array([out[k][str(j)] for k in imgs for j in by[k]]); b = np.array([dtf[k][str(j)]["dt_peak"] for k in imgs for j in by[k]])
    print("ΔT_cal 和 dt_peak 的等級相關 %.3f" % np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


if __name__ == "__main__":
    main()
