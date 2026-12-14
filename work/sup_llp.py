# -*- coding: utf-8 -*-
"""12/2 主線：彩色熱點「標籤比例學習」（LLP，learning from label proportions）—— 每個排行榜實驗批次的真比例當軟標籤。
（使用者 12/2 00:10 同意已知集與排行榜批次結果當訓練標籤。）
真比例由排行榜 Δhotspot 反推：加一片真 ≈ +0.00055、加一片假 ≈ −0.0003；拿掉一片真 ≈ −0.0005、拿掉一片假 ≈ +0.0003。
軟標籤 p（越後面的批次越優先，因為最新、最具體）：見 BATCHES；方框面板（不在任何批次）p .9；KT p .85、KF p .25；其餘 p .03（權重 .05）。
訓練：每片拆成 (y=1, w·p) 與 (y=0, w·(1−p)) 兩列；HistGB，影像分組 5 折 OOF。
輸出 work/sup_llp_scores.json；印 mix 分層內 KT vs KF AUC、各批次 OOF 平均分數 vs 真比例的等級相關。
用法：python sup_llp.py
"""
import json, os, sys
import numpy as np
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
import pu_marker as PM

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
B0 = "submission_AUTO_OBBT_EOP_FF26LIS_A80_"
# (名稱, 前檔, 後檔, 'add' 或 'rm', 真比例)
BATCHES = [
    ("CX1-20", "FINAL_" + B0[:-1] + ".json", B0 + "CX20.json", "add", .50),
    ("CX21-40", B0 + "CX20.json", B0 + "CX40.json", "add", .30),
    ("CX41-60", B0 + "CX40.json", B0 + "CX60.json", "add", .50),
    ("CX61-80", B0 + "CX60.json", "FINAL_" + B0 + "CX80.json", "add", .50),
    ("CX81-100", "FINAL_" + B0 + "CX80.json", B0 + "CX100.json", "add", .15),
    ("CX101-120", B0 + "CX100.json", B0 + "CX120.json", "add", .14),
    ("CX121-140", B0 + "CX120.json", B0 + "CX140.json", "add", .02),
    ("V2P20", "FINAL_" + B0 + "CX80.json", B0 + "CX80_V2P20.json", "add", .02),
    ("SQ13", B0 + "CX80_CL.json", B0 + "CX80_CL_SQ13.json", "add", .95),
    ("SQ45", B0 + "CX80_CL_SQ13.json", B0 + "CX80_CL_SQ45.json", "add", .88),
    ("T8CN65", B0 + "CX80_CL_SQ45.json", B0 + "CX80_CL_SQ45_T8_CN65.json", "add", .74),
    ("R2", B0 + "CX80_CL_SQ45_T8_CN65.json", P[:-1] + ".json", "add", .95),
    ("F3OUT20", P[:-1] + ".json", P + "F3OUT20.json", "add", .25),
    ("PU20", P[:-1] + ".json", P + "PU20.json", "add", .65),
    ("PU40", P + "PU20.json", P + "PU40.json", "add", .50),
    ("HN9", P + "PU40.json", P + "PU40_HN9.json", "add", .10),
    ("RM50", P + "PU40.json", P + "PU40_RM50.json", "rm", .20),
    ("RM80", P + "PU40_RM50.json", P + "PU40_RM80.json", "rm", .20),
    ("PU60", P + "PU40_RM50.json", P + "PU60_RM50.json", "add", .73),
    ("PU80", P + "PU60_RM80.json", P + "PU80_RM80.json", "add", .38),
    ("HC37", P + "PU80_RM80.json", P + "PU80_RM80_HC37.json", "rm", .54),
    ("SUPADD20", P + "PU80_RM80.json", P + "PU80_RM80_SUPADD20.json", "add", .65),
    ("SUPRM37", P + "PU80_RM80.json", P + "PU80_RM80_SUPRM37.json", "rm", .73),
    ("SUPADD40", P + "PU80_RM80_SUPADD20.json", P + "PU80_RM80_SUPADD40.json", "add", .50),
    ("SUPADD60", P + "PU80_RM80_SUPADD40.json", P + "PU80_RM80_SUPADD60.json", "add", .57),
    ("SUPADD90", P + "PU80_RM80_SUPADD60.json", P + "PU80_RM80_SUPADD90.json", "add", .51),
    ("SUPADD120", P + "PU80_RM80_SUPADD90.json", P + "PU80_RM80_SUPADD120.json", "add", .38),
]


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    import syn_eval
    d, keys, sel, by = color_base.load()
    X, names, img = PM.features(d, keys, sel)
    _, _, _, _, _, KT, KF = syn_eval.known()
    M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
    ch = lambda f: color_hot(json.load(open(os.path.join(ROOT, f), encoding="utf-8")), d, sel, by)[0]
    lab = {}; bmem = {}
    for x in KT: lab[x] = (.85, 1.0)
    for x in KF: lab[x] = (.25, .7)
    for x in M: lab[x] = (.9, 1.0)
    cache = {}
    for nm, a, b, kind, p in BATCHES:                     # 後面的批次覆蓋前面的
        for f in (a, b):
            if f not in cache:
                cache[f] = ch(f)
        S = cache[b] - cache[a] if kind == "add" else cache[a] - cache[b]
        for x in S:
            lab[x] = (p, 1.0); bmem[x] = nm
        print("%-10s %3d 片  p %.2f" % (nm, len(S), p), flush=True)
    pp = np.array([lab[x][0] if x in lab else .03 for x in keys]); ww = np.array([lab[x][1] if x in lab else .05 for x in keys])
    n = len(keys)
    X2 = np.concatenate([X, X]); y2 = np.r_[np.ones(n), np.zeros(n)]; w2 = np.r_[ww * pp, ww * (1 - pp)]; g2 = np.r_[img, img]
    oof = np.zeros(n)
    for a_, b_ in GroupKFold(5).split(X, groups=img):
        tr = np.r_[a_, a_ + n]
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
        m.fit(X2[tr], y2[tr], sample_weight=w2[tr]); oof[b_] = m.predict_proba(X[b_])[:, 1]
    kk = np.array([(x in KT or x in KF) and x not in M for x in keys]); yk = np.array([1 if x in KT else 0 for x in keys])
    mix = X[:, names.index("mix")]; idx = np.where(kk)[0]; q = np.quantile(mix[idx], [0, .2, .4, .6, .8, 1.0]); r = []
    for a_, b_ in zip(q[:-1], q[1:]):
        s = idx[(mix[idx] >= a_) & (mix[idx] <= b_)]
        if 0 < yk[s].sum() < len(s):
            r.append(roc_auc_score(yk[s], oof[s]))
    print("KT vs KF AUC %.3f；mix 分層內平均 %.3f" % (roc_auc_score(yk[kk], oof[kk]), np.mean(r)))
    bm = [(nm, p, np.mean([oof[keys.index(x)] for x in bmem if bmem[x] == nm])) for nm, a, b, kind, p in BATCHES if any(v == nm for v in bmem.values())]
    print("批次 OOF 平均 vs 真比例 等級相關 %.3f" % spearmanr([t[1] for t in bm], [t[2] for t in bm]).correlation)
    out = {}
    for (k, j), v in zip(keys, oof):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    fn = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("out=")), "sup_llp_scores.json")   # out=（12/2 fork 重現用；預設不變）
    json.dump(out, open(os.path.join(HERE, fn), "w")); print("→ work/%s" % fn)


if __name__ == "__main__":
    main()
