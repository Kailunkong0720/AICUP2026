# -*- coding: utf-8 -*-
"""12/2 主線：灰階 IR 熱點的標籤比例模型（使用者 12/2 同意排行榜結果當標籤）。
灰階面板 = preds_test_tta 中非彩色 IR 圖的全部面板；提交檔物件用 p790_quota.match 對應。
標籤（排行榜換片實驗都下降 → 換出的多為真、換進的多為假）：
  gbest8r（vs q38heavy3_gbest8，換 11，hotspot −0.0049）、gzoom（vs consq_eoFixA，換 9，−0.0049）、
  gcap1（vs consq_eoFixA，換 29，−0.0104）、GDT（vs A80，換 19，−0.0084）
  每組：換出 p .8、換進 p .2（權重 1）；目前最終檔灰階選片 p .7（權重 .3）；其餘灰階面板 p .03（權重 .05）
特徵：灰階面板全部數值欄位 + 灰階 dt_peak（同 dt_feats 公式）+ 圖內百分位 + 圖內面板數
用法：python gray_llp.py
"""
import json, os
import numpy as np
import cv2
from p790_quota import match
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FINAL = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15.json"
PAIRS = [("q38heavy3_gbest8", "submission_TC_q38heavy3_gbest8_eoL.json", "submission_TC_gbest8r_eoL.json"),
         ("gzoom", "submission_TC_consq_eoFixA.json", "submission_TC_gzoom_eoFixA.json"),
         ("gcap1", "submission_TC_consq_eoFixA.json", "submission_TC_gcap1_eoFixA.json"),
         ("GDT", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_GDT.json")]


def gray_hot(S, d, gk):
    out, kj = set(), {}
    for k in gk:
        ix = [i for i, o in enumerate(S.get(k, [])) if o["label"] in ("solar_panel", "hotspot")]
        for a, b in match([S[k][i] for i in ix], [o["points"] for o in d[k]]).items():
            kj[(k, b)] = (k, ix[a])
            if S[k][ix[a]]["label"] == "hotspot":
                out.add((k, b))
    return out, kj


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    col = {k for k, v in d.items() if any(o.get("color") for o in v)}
    gk = sorted(k for k in d if "/IR/" in k and k not in col)
    keys = [(k, j) for k in gk for j in range(len(d[k]))]
    num = sorted({f for k, j in keys[:500] for f, v in d[k][j].items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    num = [f for f in num if sum(isinstance(d[k][j].get(f), (int, float)) for k, j in keys[::20]) > 0.8 * len(keys[::20])]
    X = np.array([[float(d[k][j][f]) if isinstance(d[k][j].get(f), (int, float)) else np.nan for f in num] for k, j in keys], np.float32)
    names = list(num)
    # 灰階 dt_peak
    dt = np.zeros(len(keys), np.float32); npan = np.zeros(len(keys), np.float32); n = 0
    for k in gk:
        g = cv2.cvtColor(cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1), cv2.COLOR_BGR2GRAY).astype(np.float32)
        nb = g >= 10; g0 = float(np.percentile(g[nb], 1)) if nb.any() else 0.0
        st = []
        for o in d[k]:
            m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(o["points"])).astype(np.int32)], 1)
            v = g[m.astype(bool)]; st.append((np.median(v), np.percentile(v, 98)) if v.size else (np.nan, np.nan))
        gn = np.nanmedian([s[0] for s in st]); den = max(gn - g0, 5.0)
        for s in st:
            dt[n] = (s[1] - gn) / den; npan[n] = len(d[k]); n += 1
    X = np.column_stack([X, dt, npan]); names += ["gray_dt", "n_panels"]
    img = np.array([k for k, j in keys])
    for f in ("gray_dt", "hot_gbest8", "hot_big8"):
        if f in names:
            c = names.index(f); col_ = np.zeros(len(keys), np.float32)
            for k in gk:
                m = img == k; col_[m] = pct_rank(X[m, c]) if m.sum() > 1 else 0.5
            X = np.column_stack([X, col_]); names.append(f + "_imgpct")
    print("灰階面板 %d、特徵 %d" % (len(keys), len(names)), flush=True)
    L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
    cur, kj = gray_hot(L(FINAL), d, gk)
    lab = {x: (.7, .3) for x in cur}
    for nm, a, b in PAIRS:
        A_, B_ = gray_hot(L(a), d, gk)[0], gray_hot(L(b), d, gk)[0]
        out_, in_ = A_ - B_, B_ - A_
        for x in out_: lab[x] = (.8, 1.0)
        for x in in_: lab[x] = (.2, 1.0)
        print("%-18s 換出 %d、換進 %d" % (nm, len(out_), len(in_)), flush=True)
    pp = np.array([lab[x][0] if x in lab else .03 for x in keys]); ww = np.array([lab[x][1] if x in lab else .05 for x in keys])
    N = len(keys); X2 = np.concatenate([X, X]); y2 = np.r_[np.ones(N), np.zeros(N)]; w2 = np.r_[ww * pp, ww * (1 - pp)]
    oof = np.zeros(N)
    for a_, b_ in GroupKFold(5).split(X, groups=img):
        tr = np.r_[a_, a_ + N]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
        m.fit(X2[tr], y2[tr], sample_weight=w2[tr]); oof[b_] = m.predict_proba(X[b_])[:, 1]
    from sklearn.metrics import roc_auc_score
    lk = [n_ for n_, x in enumerate(keys) if x in lab and lab[x][1] == 1.0]
    print("換出 vs 換進 OOF AUC %.3f（n=%d）" % (roc_auc_score([1 if pp[i] > .5 else 0 for i in lk], oof[lk]), len(lk)))
    U = sorted([n_ for n_, x in enumerate(keys) if x not in cur and x in kj], key=lambda i: -oof[i])
    print("目前灰階選片 %d；未選灰階面板 OOF ≥ .5 / .4 / .3：%d / %d / %d；前 20 範圍 %.3f–%.3f" % (
        len(cur), sum(oof[i] >= .5 for i in U), sum(oof[i] >= .4 for i in U), sum(oof[i] >= .3 for i in U), oof[U[19]], oof[U[0]]))
    print("目前選片 OOF 中位 %.3f" % np.median([oof[keys.index(x)] for x in cur]))
    json.dump({"%s|%d" % keys[i]: round(float(oof[i]), 6) for i in range(N)}, open(os.path.join(HERE, "gray_llp_scores.json"), "w"))


if __name__ == "__main__":
    main()
