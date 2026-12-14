# -*- coding: utf-8 -*-
"""[fork-2] 彩色熱點排序模型的「校準」—— 批次留一驗證（12/02，主線指派）。
問題：LLPADD20 依 sup_llp 分數挑「未選池」前 20，模型預測 .5–.64、實際約 12% 真 → 對剩下的未選高分片嚴重高估。
標籤（同 work/sup_llp.py；使用者 12/2 同意以排行榜反推的已知集與批次結果當訓練標籤）：
  KT p .85（w 1）、KF p .25（w .7）、方框面板 p .9（w 1）、27 個批次 p = 反推真比例（w 1，後面的批次覆蓋前面的），其餘 p .03（w .05）；
  另加 7 個 sup_llp 之後的批次（提交紀錄 / 看板反推）：LLPADD20 加 .12、LLPRM15 刪 .25、ENSRM10 刪 .75、GT120A15 加 .33、
  GTPU80RM10 刪 .40、GTS90RM10 刪 .80、GTCXRM10 刪 .50（刪片批的 p = 被刪面板中真的比例）。
  每片拆成 (y=1, w·p) 與 (y=0, w·(1−p)) 兩列。
驗證：
  R27 = 只用 sup_llp 的 27 批訓練（= LLPADD20 當時的模型），對 27 批做批次留一，7 個新批次完全沒進訓練 → 直接看預測 vs 真比例；
  R34 = 34 批全部，批次留一。留一時拿掉「和該批面板有交集的所有批次」的面板標籤（含 KT / KF / 方框標籤），例：GT120A15 ⊂ SUPADD120 一起拿掉。
  指標：每批（留出）平均預測 − 真比例；三個目標批 SUPADD120（.38）、LLPADD20（.12）、GT120A15（.33）不可高估；
        另印 mix 分層內 KT vs KF AUC（排序能力，同 sup_llp）。
模型：hgb（sup_llp 參數）、hgb_bag（5 seed × 影像 bootstrap）、特徵子集（ext / judge / +cg）、logit（全域百分位特徵 + L2 logistic）、mlp（小 MLP，軟標籤加權 BCE）、
     *_iw（選擇偏差修正：依 mix × f3 名次分層，標籤面板權重 × 「最終檔未選池」分布 / 標籤分布，夾在 [.2, 5]）。
用法：python fork2_llp_cal.py eval [models=hgb,hgb_bag,...]
      python fork2_llp_cal.py final model=<名稱>   → work/fork2_llpcal_<名稱>_scores.json + 未選池前 20 預測與重疊
"""
import json, os, sys, time
import numpy as np
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
import pu_marker as PM
import sup_llp as SL
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = SL.P + "PU80_RM80_SUPADD90"
FINAL = P + "_LLPRM15_GTPU80RM10.json"
EXTRA = [
    ("LLPADD20", P + ".json", P + "_LLPADD20.json", "add", .12),
    ("LLPRM15", P + ".json", P + "_LLPRM15.json", "rm", .25),
    ("ENSRM10", P + "_LLPRM15.json", P + "_LLPRM15_ENSRM10.json", "rm", .75),
    ("GT120A15", P + "_LLPRM15.json", P + "_LLPRM15_GT120A15.json", "add", .33),
    ("GTPU80RM10", P + "_LLPRM15.json", FINAL, "rm", .40),
    ("GTS90RM10", FINAL, P + "_LLPRM15_GTPU80RM10_GTS90RM10.json", "rm", .80),
    ("GTCXRM10", FINAL, P + "_LLPRM15_GTPU80RM10_GTCXRM10.json", "rm", .50),
]
TARGETS = ["SUPADD120", "LLPADD20", "GT120A15"]
# 主線 12/2 主要門檻：sup_llp 27 批之後、模型沒看過的 6 批（真 .12 / .33 / .75 / .40 / .80 / .50）
SIX = ["LLPADD20", "GT120A15", "ENSRM10", "GTPU80RM10", "GTS90RM10", "GTCXRM10"]
CMP = {"LLPADD20": EXTRA[0][1:3], "SUPADD120": SL.BATCHES[-1][1:3], "GT120A15": EXTRA[3][1:3],
       "F3OUT20": [b for b in SL.BATCHES if b[0] == "F3OUT20"][0][1:3], "V2P20": [b for b in SL.BATCHES if b[0] == "V2P20"][0][1:3]}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_D = {}


def data():
    if _D:
        return _D
    import syn_eval
    d, keys, sel, by = color_base.load()
    X, names, img = PM.features(d, keys, sel)
    CG = json.load(open(os.path.join(HERE, "cell_grid_feats.json")))
    cgn = sorted(next(iter(next(iter(CG.values())).values())))
    Xcg = np.array([[CG.get(k, {}).get(str(j), {}).get(f, np.nan) for f in cgn] for k, j in keys], np.float32)
    _, _, _, _, _, KT, KF = syn_eval.known()
    M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
    cache = {}

    def ch(f):
        if f not in cache:
            cache[f] = color_hot(json.load(open(os.path.join(ROOT, f), encoding="utf-8")), d, sel, by)[0]
        return cache[f]
    batches = []
    for nm, a, b, kind, p in SL.BATCHES + EXTRA:
        S = ch(b) - ch(a) if kind == "add" else ch(a) - ch(b)
        batches.append((nm, kind, p, S))
    cur = ch(FINAL)
    kj = color_hot(json.load(open(os.path.join(ROOT, FINAL), encoding="utf-8")), d, sel, by)[1]
    conf = np.array([d[k][j]["conf"] for k, j in keys])
    pool = np.array([(x not in cur) and (x in kj) and c >= 0.65 for x, c in zip(keys, conf)])
    R = {f: pct_rank(X[:, names.index(f)]) for f in ("dt_peak", "conan_pvhsd_max", "conan_hsa_r0", "mix")}
    f3 = (R["dt_peak"] + R["conan_pvhsd_max"] + R["conan_hsa_r0"]) / 3
    _D.update(d=d, keys=keys, X=X, names=names, img=img, Xcg=Xcg, cgn=cgn, KT=KT, KF=KF, M=M, batches=batches,
              pool=pool, mixr=R["mix"], f3=f3, cmp={n: ch(b) - ch(a) for n, (a, b) in CMP.items()}, cur=cur)
    log("面板 %d、特徵 %d + 網格 %d；批次 %d；最終檔未選池 %d" % (len(keys), len(names), len(cgn), len(batches), pool.sum()))
    return _D


def labels(names_in):
    """依批次名單（names_in 之內的批次才用）組 p / w；回傳 p, w, 批次成員 {名: index 陣列}。"""
    D = data(); keys = D["keys"]; ix = {x: n for n, x in enumerate(keys)}
    p = np.full(len(keys), .03); w = np.full(len(keys), .05)
    for x in D["KT"]:
        p[ix[x]], w[ix[x]] = .85, 1.0
    for x in D["KF"]:
        p[ix[x]], w[ix[x]] = .25, .7
    for x in D["M"]:
        p[ix[x]], w[ix[x]] = .9, 1.0
    mem = {}
    for nm, kind, pr, S in D["batches"]:
        idx = np.array(sorted(ix[x] for x in S), int); mem[nm] = idx
        if nm in names_in:
            p[idx], w[idx] = pr, 1.0
    return p, w, mem


def feats(var):
    D = data(); X, names = D["X"], D["names"]
    ext = [n for n in names if n.startswith(("dt_", "img_gn", "conan_", "fork2_", "main_pvhsd"))]
    if var.startswith("ext"):
        cols = [names.index(n) for n in ext]; return X[:, cols]
    if var.startswith("judge"):
        cols = [n for n in range(len(names)) if names[n] not in ext]; return X[:, cols]
    if var.startswith("cg"):
        return np.column_stack([X, D["Xcg"]])
    return X


def iw_weights(w, labeled):
    """選擇偏差修正：mix 名次 5 層 × f3 名次 4 層；標籤面板權重 × (未選池比例 / 標籤比例)。"""
    D = data()
    s = np.minimum((D["mixr"] * 5).astype(int), 4) * 4 + np.minimum((D["f3"] * 4).astype(int), 3)
    out = w.copy()
    for c in np.unique(s):
        tgt = (D["pool"] & (s == c)).sum() / D["pool"].sum(); lab = (labeled & (s == c)).sum() / max(labeled.sum(), 1)
        if lab > 0:
            out[labeled & (s == c)] *= np.clip(tgt / lab, .2, 5.0)
    return out


def fit_predict(model, X, p, w, tr, seed=0, img=None):
    """tr = 進訓練的面板（布林）；回傳全部面板的預測機率。"""
    n = len(p)
    if model.startswith("hgb"):
        from sklearn.ensemble import HistGradientBoostingClassifier
        seeds = [seed] if not model.startswith("hgb_bag") else list(range(5))
        img = data()["img"] if img is None else img; out = np.zeros(n)
        for s in seeds:
            t = np.where(tr)[0]
            if model.startswith("hgb_bag"):
                rng = np.random.default_rng(100 + s); ui = np.unique(img[t])
                pick = set(rng.choice(ui, len(ui), replace=True)); t = t[np.isin(img[t], list(pick))]
            X2 = np.concatenate([X[t], X[t]]); y2 = np.r_[np.ones(len(t)), np.zeros(len(t))]; w2 = np.r_[w[t] * p[t], w[t] * (1 - p[t])]
            m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=1.0, random_state=s)
            m.fit(X2, y2, sample_weight=w2); out += m.predict_proba(X)[:, 1]
        return out / len(seeds)
    Z = np.column_stack([pct_rank(np.nan_to_num(X[:, c], nan=np.nanmin(X[:, c]) - 1 if np.isfinite(X[:, c]).any() else 0)) for c in range(X.shape[1])])
    t = np.where(tr)[0]
    if model.startswith("logit"):
        from sklearn.linear_model import LogisticRegression
        X2 = np.concatenate([Z[t], Z[t]]); y2 = np.r_[np.ones(len(t)), np.zeros(len(t))]; w2 = np.r_[w[t] * p[t], w[t] * (1 - p[t])]
        m = LogisticRegression(C=0.05, max_iter=2000).fit(X2, y2, sample_weight=w2)
        return m.predict_proba(Z)[:, 1]
    if model.startswith("mlp"):
        import torch
        torch.manual_seed(seed)
        xt = torch.tensor(Z[t], dtype=torch.float32); pt = torch.tensor(p[t], dtype=torch.float32); wt = torch.tensor(w[t], dtype=torch.float32)
        net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], 64), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        for ep in range(60):
            perm = torch.randperm(len(t))
            for b in range(0, len(t), 512):
                i = perm[b:b + 512]
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(xt[i]).squeeze(1), pt[i], reduction="none") * wt[i]).sum() / wt[i].sum()
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor(Z, dtype=torch.float32)).squeeze(1)).numpy()
    raise ValueError(model)


def strat_auc(s):
    from sklearn.metrics import roc_auc_score
    D = data(); keys = D["keys"]
    kk = np.array([(x in D["KT"] or x in D["KF"]) and x not in D["M"] for x in keys]); yk = np.array([1 if x in D["KT"] else 0 for x in keys])
    mix = D["X"][:, D["names"].index("mix")]; idx = np.where(kk)[0]; q = np.quantile(mix[idx], [0, .2, .4, .6, .8, 1.0]); r = []
    for a, b in zip(q[:-1], q[1:]):
        t = idx[(mix[idx] >= a) & (mix[idx] <= b)]
        if 0 < yk[t].sum() < len(t):
            r.append(roc_auc_score(yk[t], s[t]))
    return float(np.mean(r))


def lobo(model, regime):
    """回傳 {批次: (預測平均, 真比例, 種類)}。"""
    D = data()
    use = [b[0] for b in SL.BATCHES] + ([b[0] for b in EXTRA] if regime == "R34" else [])
    p, w, mem = labels(set(use))
    var = model.split("_")[0] if model.split("_")[0] in ("ext", "judge", "cg") else ""
    X = feats(var) if var else D["X"]
    mdl = model[len(var) + 1:] if var else model
    iw = mdl.endswith("_iw"); mdl = mdl[:-3] if iw else mdl
    res = {}
    if regime == "R27":                      # 7 個新批次完全沒進訓練：一次訓練全部 27 批即可預測
        tr = np.ones(len(p), bool)
        ww = iw_weights(w, w >= .7) if iw else w
        pr = fit_predict(mdl, X, p, ww, tr)
        for nm, kind, prop, S in D["batches"][len(SL.BATCHES):]:
            res[nm] = (float(pr[mem[nm]].mean()), prop, kind)
        res["_auc"] = strat_auc(pr)
    jobs = []
    for nm, kind, prop, S in D["batches"]:
        if nm not in use:
            continue
        H = set(mem[nm].tolist())
        for nm2 in use:                                    # 和這批有交集的批次一起拿掉
            if H & set(mem[nm2].tolist()):
                H |= set(mem[nm2].tolist())
        tr = np.ones(len(p), bool); tr[list(H)] = False
        ww = iw_weights(w, (w >= .7) & tr) if iw else w
        jobs.append((nm, kind, prop, tr, ww))
    from joblib import Parallel, delayed
    nj = int(os.environ.get("CAL_JOBS", 5))
    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, 20 // nj)))
    prs = Parallel(n_jobs=nj, backend="loky")(delayed(fit_predict)(mdl, X, p, ww, tr, 0, D["img"]) for nm, kind, prop, tr, ww in jobs)
    for (nm, kind, prop, tr, ww), pr in zip(jobs, prs):
        res[nm] = (float(pr[mem[nm]].mean()), prop, kind)
    return res


def evaluate(models):
    out = {}
    for regime in ("R27", "R34"):
        for m in models:
            t0 = time.time(); r = lobo(m, regime); out[(regime, m)] = r
            err = [v[0] - v[1] for k, v in r.items() if not k.startswith("_")]
            late = [r[k][0] - r[k][1] for k in ("SUPADD120", "LLPADD20", "GT120A15", "GTPU80RM10", "GTS90RM10", "GTCXRM10", "ENSRM10", "LLPRM15") if k in r]
            from scipy.stats import spearmanr
            six = [k for k in SIX if k in r]
            sx = "6 批 ρ %+.2f MAE %.3f [%s]" % (spearmanr([r[k][1] for k in six], [r[k][0] for k in six]).correlation,
                                                np.mean([abs(r[k][0] - r[k][1]) for k in six]), " ".join("%.2f" % r[k][0] for k in six))
            log("%s %-16s %s｜MAE %.3f 偏差 %+.3f｜後期 8 批 MAE %.3f 偏差 %+.3f｜%s｜%s（%.0f s）" % (
                regime, m, sx, np.mean(np.abs(err)), np.mean(err), np.mean(np.abs(late)), np.mean(late),
                "  ".join("%s %.2f→%.2f" % (t, r[t][1], r[t][0]) for t in TARGETS if t in r),
                "分層 AUC %.3f" % r["_auc"] if "_auc" in r else "", time.time() - t0))
    json.dump({"%s|%s" % k: v for k, v in out.items()}, open(os.path.join(HERE, "runs", "fork2_llp_cal.json"), "w"), ensure_ascii=False, indent=1)
    print("\n每批（留出）：真比例 → 各模型預測（R34）")
    ms = [m for m in models]
    print("%-11s %4s %5s " % ("批次", "種類", "真") + " ".join("%9s" % m[:9] for m in ms))
    for nm, kind, prop, S in data()["batches"]:
        print("%-11s %4s %5.2f " % (nm, kind, prop) + " ".join("%9.2f" % out[("R34", m)][nm][0] for m in ms))


def final(model):
    D = data(); keys = D["keys"]
    p, w, mem = labels(set(b[0] for b in SL.BATCHES + EXTRA))
    var = model.split("_")[0] if model.split("_")[0] in ("ext", "judge", "cg") else ""
    X = feats(var) if var else D["X"]
    mdl = model[len(var) + 1:] if var else model
    iw = mdl.endswith("_iw"); mdl = mdl[:-3] if iw else mdl
    ww = iw_weights(w, w >= .7) if iw else w
    pr = fit_predict(mdl, X, p, ww, np.ones(len(p), bool))
    out = {}
    for (k, j), v in zip(keys, pr):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    fn = "fork2_llpcal_%s_scores.json" % model
    json.dump(out, open(os.path.join(HERE, fn), "w"))
    pool = np.where(D["pool"])[0]; top = pool[np.argsort(-pr[pool], kind="stable")[:20]]
    T = {keys[i] for i in top}
    log("→ work/%s；分層 AUC %.3f；最終檔未選池 %d 片，前 20 預測平均 %.3f（%.3f–%.3f）" % (
        fn, strat_auc(pr), len(pool), pr[top].mean(), pr[top].min(), pr[top].max()))
    for n, S in D["cmp"].items():
        log("   和 %-9s（%d 片）重疊 %d" % (n, len(S), len(T & S)))
    return pr, T


def six(models):
    """主要門檻快速版：只用 27 批訓練一次（R27），看 6 個新批次的平均預測 vs 真比例；同時算現有兩個分數檔當對照。"""
    from scipy.stats import spearmanr
    D = data(); keys = D["keys"]
    p, w, mem = labels(set(b[0] for b in SL.BATCHES))
    rows = []
    for fn in ("sup_llp_scores.json", "llp_cnn_scores.json"):
        if os.path.exists(os.path.join(HERE, fn)):
            J = json.load(open(os.path.join(HERE, fn))); rows.append((fn, np.array([J[k][str(j)] for k, j in keys]), None))
    for m in models:
        var = m.split("_")[0] if m.split("_")[0] in ("ext", "judge", "cg") else ""
        X = feats(var) if var else D["X"]
        mdl = m[len(var) + 1:] if var else m
        iw = mdl.endswith("_iw"); mdl = mdl[:-3] if iw else mdl
        ww = iw_weights(w, w >= .7) if iw else w
        t0 = time.time(); rows.append((m, fit_predict(mdl, X, p, ww, np.ones(len(p), bool)), time.time() - t0))
    truth = {b[0]: b[4] for b in EXTRA}
    print("%-22s %6s %6s  %s" % ("模型（27 批訓練）", "ρ", "MAE", "  ".join("%s(%.2f)" % (k, truth[k]) for k in SIX)))
    for nm, pr, sec in rows:
        v = [float(pr[mem[k]].mean()) for k in SIX]
        print("%-22s %+6.2f %6.3f  %s%s" % (nm[:22], spearmanr([truth[k] for k in SIX], v).correlation, np.mean([abs(a - truth[k]) for a, k in zip(v, SIX)]),
              "  ".join("%*.2f" % (len(k) + 6, a) for a, k in zip(v, SIX)), "" if sec is None else "（%.0f s，分層 AUC %.3f）" % (sec, strat_auc(pr))), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "six":
        six(o.get("models", "hgb,hgb_iw,hgb_bag,ext_hgb,judge_hgb,cg_hgb,logit,logit_iw,mlp,mlp_iw").split(","))
    elif sys.argv[1] == "eval":
        evaluate(o.get("models", "hgb,hgb_iw,hgb_bag,ext_hgb,judge_hgb,cg_hgb,logit,logit_iw,mlp").split(","))
    else:
        final(o["model"])
