# -*- coding: utf-8 -*-
"""[fork-3] 12/01 方法 ①：每張彩色圖的預期熱點數（標籤偏移 EM）→ 依「預期數 − 已選數」重新分配只加名額。
文獻：Saerens, Latinne & Decaestecker, Neural Computation 2002（EM 依新先驗調整後驗）；Alexandari et al., ICML 2020（校準 + EM）；
      Garg et al., NeurIPS 2021（BBE，混合比例估計）。
步驟：
  1. 校準：上色訓練集（真標籤）上，以 f3 的三個名次（dt、PV-HSD 偵測器、HSA R0；名次在同一資料集 / 場地內計算，同測試端 conan_cx_build 的 pct_rank）
     + f3 本身做邏輯迴歸 → p_i（對應訓練先驗 π_s）。
  2. 整體先驗：測試集 EM（p_i(π) = r·p / (r·p + r'·(1−p))，r = π/π_s、r' = (1−π)/(1−π_s)；π ← mean p_i(π)）。
  3. 每張圖：π_img ← (Σ p_i(π_img) + a·π_g) / (n_img + a)（向整體先驗收縮，a 個假想面板）→ 預期熱點數 E_img = Σ p_i(π_img)。
  4. 只加：deficit_img = E_img − 已選數（12/01 驗證後改用「整體 EM」的每圖期望數，見 val）；每次把名額給剩餘 deficit 最大的圖（給一片 deficit 減 1），圖內選 f3 最高、未選、偵測信心 ≥ 0.65 的片（不受 mix 池限制）。
驗證（上色訓練三場地留一：兩場地校準、第三場地評估）：每圖數量 MAE / 相關、總數估計；加片準度（模擬「已選 = 場地內 f3 前 M 名，M = 一半正樣本」，
      比較 全域 f3 往下（= F3OUT）/ deficit 分配 / 每圖調整後驗排序）。
用法：
  python fork3_quota.py val [a=20]
  python fork3_quota.py test [a=20] [k=20,40] [base=submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL.json]
"""
import collections, csv, hashlib, json, os, sys
import numpy as np
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RUNS = os.path.join(HERE, "runs")
TEST_FIELDS = ["dt_dt_peak_scores.json", "conan_pvhsd_max_scores.json", "conan_hsa_r0_scores.json"]


def load_synth():
    R = list(csv.DictReader(open(os.path.join(RUNS, "conan_synth_pvhsd.csv"), encoding="utf-8")))
    H = {(r["image"], r["panel"]): float(r["hsa_r0"]) for r in csv.DictReader(open(os.path.join(RUNS, "conan_synth_hsa.csv"), encoding="utf-8"))}
    img = np.array([r["image"] for r in R]); y = np.array([int(r["label"]) for r in R])
    X = np.stack([[float(r["dt"]) for r in R], [float(r["pvhsd"]) for r in R], [H[(r["image"], r["panel"])] for r in R]], 1)
    folds = json.load(open(os.path.join(HERE, "folds.json"))); fold = np.full(len(y), -1)
    for f in ("0", "1", "2"):
        fold[np.isin(img, folds[f])] = int(f)
    return X, y, img, fold


def feats(X):
    """同一資料集內的名次（3 欄）+ f3（名次平均）。"""
    R = np.stack([pct_rank(X[:, c]) for c in range(X.shape[1])], 1)
    return np.concatenate([R, R.mean(1, keepdims=True)], 1)


def fit_calib(F, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, max_iter=2000).fit(F, y), float(y.mean())


def adjust(p, pi, pis):
    r, r2 = pi / pis, (1 - pi) / (1 - pis)
    return r * p / (r * p + r2 * (1 - p))


def em_global(p, pis, it=200):
    pi = pis
    for _ in range(it):
        new = float(adjust(p, pi, pis).mean())
        if abs(new - pi) < 1e-7:
            break
        pi = new
    return pi


def em_image(p, img, pis, pig, a, it=100):
    out = np.zeros(len(p)); E = {}
    for u in np.unique(img):
        m = img == u; pi = pig; n = m.sum()
        for _ in range(it):
            q = adjust(p[m], pi, pis); new = (q.sum() + a * pig) / (n + a)
            if abs(new - pi) < 1e-8:
                break
            pi = new
        out[m] = adjust(p[m], pi, pis); E[u] = float(out[m].sum())
    return out, E


def allocate(f3, img, selected, eligible, E, k):
    """deficit 分配：每次給剩餘 deficit 最大的圖一片（圖內 f3 最高、未選、eligible）。"""
    sel_cnt = collections.Counter(img[selected])
    deficit = {u: E.get(u, 0.0) - sel_cnt.get(u, 0) for u in np.unique(img)}
    pools = {}
    for i in np.argsort(-f3, kind="stable"):
        if eligible[i] and not selected[i]:
            pools.setdefault(img[i], []).append(i)
    picks = []
    while len(picks) < k:
        cand = [u for u in pools if pools[u]]
        if not cand:
            break
        u = max(cand, key=lambda u: (deficit[u], f3[pools[u][0]]))
        picks.append(pools[u].pop(0)); deficit[u] -= 1
    return picks


def validate(a):
    X, y, img, fold = load_synth()
    print("上色訓練：%d 片、%d 熱點、%d 張圖；各場地熱點 %s" % (len(y), y.sum(), len(set(img)), [int(y[fold == f].sum()) for f in (0, 1, 2)]))
    for f in (0, 1, 2):
        tr = [g for g in (0, 1, 2) if g != f]
        Ftr = np.concatenate([feats(X[fold == g]) for g in tr]); ytr = np.concatenate([y[fold == g] for g in tr])
        clf, pis = fit_calib(Ftr, ytr)
        m = fold == f; Fte = feats(X[m]); yy = y[m]; ii = img[m]; f3 = Fte[:, 3]
        p = clf.predict_proba(Fte)[:, 1]; pig = em_global(p, pis)
        true = collections.Counter(ii[yy == 1]); imgs = np.unique(ii)
        tc = np.array([true.get(u, 0) for u in imgs])
        print("\n場地 %d：%d 片、%d 熱點（實際先驗 %.4f）；訓練先驗 %.4f → EM 估計 %.4f" % (f, m.sum(), yy.sum(), yy.mean(), pis, pig))
        est = {"不調整 Σp": {u: float(p[ii == u].sum()) for u in imgs},
               "整體 EM": {u: float(adjust(p[ii == u], pig, pis).sum()) for u in imgs}}
        for aa in (5, a, 100):
            est["每圖 EM a=%d" % aa] = em_image(p, ii, pis, pig, aa)[1]
        for nm, E in est.items():
            e = np.array([E[u] for u in imgs])
            print("  %-14s 總數 %6.1f（實際 %d）｜每圖 MAE %.3f｜相關 %.3f" % (nm, e.sum(), tc.sum(), np.abs(e - tc).mean(), np.corrcoef(e, tc)[0, 1] if tc.std() > 0 else np.nan))
        # 加片模擬
        M = int(round(0.5 * yy.sum())); order = np.argsort(-f3, kind="stable")
        selected = np.zeros(m.sum(), bool); selected[order[:M]] = True
        elig = np.ones(m.sum(), bool)
        q_img, E_img = em_image(p, ii, pis, pig, a)
        for K in sorted({max(5, int(round(0.1 * yy.sum()))), max(5, int(round(0.25 * yy.sum())))}):
            g = [i for i in order if not selected[i]][:K]
            d = allocate(f3, ii, selected, elig, E_img, K)
            dg = allocate(f3, ii, selected, elig, est["整體 EM"], K)
            pp = [i for i in np.argsort(-q_img, kind="stable") if not selected[i]][:K]
            print("  已選 f3 前 %d（含 %d 熱點）→ 加 %d：全域 f3 往下 %.3f｜deficit 分配（每圖 EM）%.3f｜deficit 分配（整體 EM）%.3f｜每圖調整後驗 %.3f" % (
                M, int(yy[selected].sum()), K, yy[g].mean(), yy[d].mean(), yy[dg].mean(), yy[pp].mean()))


def test(a, ks, base):
    import color_base
    from fs_eval import color_hot
    X, y, img, fold = load_synth()
    Ftr = np.concatenate([feats(X[fold == g]) for g in (0, 1, 2)]); ytr = np.concatenate([y[fold == g] for g in (0, 1, 2)])
    clf, pis = fit_calib(Ftr, ytr)
    d, keys, sel, by = color_base.load()
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    T = np.stack([[json.load(open(os.path.join(HERE, f)))[k][str(j)] for k, j in keys] for f in TEST_FIELDS], 1).astype(float)
    Ft = feats(T); f3 = Ft[:, 3]; p = clf.predict_proba(Ft)[:, 1]
    timg = np.array([k for k, j in keys]); pig = em_global(p, pis)
    q, Ei = em_image(p, timg, pis, pig, a)
    # 12/01 驗證：每圖 EM 的數量誤差比整體 EM 大、deficit 分配也較差 → 分配改用整體 EM 的每圖期望數（Ei 只輸出參考）
    E = {u: float(adjust(p[timg == u], pig, pis).sum()) for u in np.unique(timg)}
    selected = np.array([x in cur for x in keys]); conf = np.array([d[k][j]["conf"] for k, j in keys])
    elig = np.array([(conf[n] >= 0.65) and (keys[n] in kj2obj) for n in range(len(keys))])
    sc = collections.Counter(timg[selected])
    out = {u: dict(E=round(E[u], 3), E_img=round(Ei[u], 3), sel=int(sc.get(u, 0)), n=int((timg == u).sum())) for u in E}
    json.dump(out, open(os.path.join(HERE, "fork3_quota_expected.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    Es = np.array([v["E"] for v in out.values()]); Ss = np.array([v["sel"] for v in out.values()])
    print("訓練先驗 %.4f → 測試整體 EM 先驗 %.4f；預期熱點總數 %.0f（不調整 Σp %.0f）；目前彩色選片 %d" % (pis, pig, Es.sum(), p.sum(), selected.sum()))
    print("每圖：預期 − 已選 > 1 的圖 %d 張、< −1 的圖 %d 張；deficit 前 8：%s" % (
        ((Es - Ss) > 1).sum(), ((Es - Ss) < -1).sum(),
        [(u.split("/")[-1], v["E"], v["sel"]) for u, v in sorted(out.items(), key=lambda kv: -(kv[1]["E"] - kv[1]["sel"]))[:8]]))
    reasons = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj2obj[x]])
    reason = reasons.most_common(1)[0][0]
    picks = allocate(f3, timg, selected, elig, E, max(ks))
    for k in ks:
        S2 = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
        for n in picks[:k]:
            kk, i = kj2obj[keys[n]]; S2[kk][i] = {"label": "hotspot", "points": S2[kk][i]["points"], "reason": reason}
        name = base.replace(".json", "_Q%d.json" % k)
        json.dump(S2, open(os.path.join(ROOT, name), "w", encoding="utf-8"), ensure_ascii=False)
        ims = collections.Counter(timg[picks[:k]])
        print("→ %s（SHA-256 %s）｜f3 中位 %.3f｜分到 %d 張圖 %s" % (name, hashlib.sha256(open(os.path.join(ROOT, name), "rb").read()).hexdigest().upper(),
              np.median(f3[picks[:k]]), len(ims), ims.most_common(5)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        validate(int(o.get("a", 20)))
    else:
        test(int(o.get("a", 20)), [int(x) for x in o.get("k", "20,40").split(",")], o.get("base", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL.json"))
