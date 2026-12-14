# -*- coding: utf-8 -*-
"""12/1 晚 主線：方框面板 = 彩色測試域的已標記正例 → PU 學習（Elkan & Noto 2008）重排未選面板。全自動、不讀排行榜已知集。
正例 P：第 2 輪方框 CNN 的方框面板（sq_cnn_hits_r2_f.json → sq_cnn_add.panels）
未標記 U：base 沒選、也沒有方框的彩色面板（目前選片中沒方框的不進訓練，避免把多數為真的選片當負例）
特徵：preds_test_tta 每片全部數值欄位（歷來判斷者 / 分類器 / VLM / palette-DG …）+ dt_feats 4 項 + 外部分數（PV-HSD、HSA、pvpanel all / v2、MuSc top5、YOLO11l、P2）
     + 每張圖內百分位（dt_peak、PV-HSD、HSA、mix）
模型：HistGradientBoosting，影像分組 5 折 → 交叉驗證 AUC / AP（P vs U），和 f3、mix 比；全資料模型給 U 打分
輸出：work/pu_marker_scores.json（{影像: {面板: 分數}}，選片與方框面板也打分）、印出 U 前 60 名
用法：python pu_marker.py base=<提交檔>
"""
import json, os, sys
import numpy as np
import color_base
from fs_eval import color_hot
from mix_scores import pct_rank
import sq_cnn_add as A

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
# 12/1 晚 fork（重現用）：可選 p2= / out=，預設 = 原本寫死的檔名（行為不變）
P2_SRC = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("p2=")), "sq_cnn_hits_r2_f.json")
OUT_NAME = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("out=")), "pu_marker_scores.json")
EXT = ["conan_pvhsd_max_scores.json", "conan_hsa_r0_scores.json", "conan_pvpanel_all_scores.json", "conan_pvpanel_v2_scores.json",
       "fork2_musc_top5_scores.json", "fork2_pvhsd_l11_max_scores.json", "main_pvhsd_p2_max_scores.json"]


def features(d, keys, sel):
    num = sorted({f for k, j in keys[:200] for f, v in d[k][j].items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    num = [f for f in num if all(isinstance(d[k][j].get(f), (int, float)) for k, j in keys[::50])]
    X = [[float(d[k][j].get(f, np.nan)) if isinstance(d[k][j].get(f), (int, float)) else np.nan for f in num] for k, j in keys]
    names = list(num)
    DT = json.load(open(os.path.join(HERE, "dt_feats.json")))
    for f in ("dt_peak", "dt_mean", "dt_peakl", "img_gn"):
        for r, (k, j) in zip(X, keys):
            r.append(DT[k][str(j)][f])
        names.append(f)
    for e in EXT:
        E = json.load(open(os.path.join(HERE, e)))
        for r, (k, j) in zip(X, keys):
            r.append(float(E.get(k, {}).get(str(j), np.nan)))
        names.append(e.replace("_scores.json", ""))
    for r, (k, j) in zip(X, keys):
        r.append(float(sel[k][j]["mix"]))
    names.append("mix")
    X = np.array(X, np.float32)
    img = np.array([k for k, j in keys])
    for f in ("dt_peak", "conan_pvhsd_max", "conan_hsa_r0", "mix"):
        c = names.index(f) if f in names else None
        if c is None:
            continue
        col = np.zeros(len(keys), np.float32)
        for k in set(img):
            m = img == k; col[m] = pct_rank(X[m, c])
        X = np.column_stack([X, col]); names.append(f + "_imgpct")
    return X, names, img


def main(base):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score, average_precision_score
    d, keys, sel, by = color_base.load()
    P = set(A.panels(json.load(open(os.path.join(HERE, P2_SRC))), sel, by))
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj = color_hot(S, d, sel, by)
    X, names, img = features(d, keys, sel)
    print("特徵 %d 個；面板 %d" % (len(names), len(keys)), flush=True)
    y = np.array([1 if x in P else 0 for x in keys]); tr = np.array([(x in P) or (x not in cur) for x in keys])
    Xt, yt, gt = X[tr], y[tr], img[tr]
    oof = np.zeros(len(yt))
    for a, b in GroupKFold(5).split(Xt, yt, gt):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
        m.fit(Xt[a], yt[a]); oof[b] = m.predict_proba(Xt[b])[:, 1]
    f3 = sum(pct_rank(X[:, names.index(c)]) for c in ("dt_peak", "conan_pvhsd_max", "conan_hsa_r0")) / 3
    mix = X[:, names.index("mix")]
    print("P %d / U %d；交叉驗證 PU 模型 AUC %.3f AP %.3f ｜ f3 AUC %.3f AP %.3f ｜ mix AUC %.3f AP %.3f" % (
        yt.sum(), (1 - yt).sum(), roc_auc_score(yt, oof), average_precision_score(yt, oof),
        roc_auc_score(yt, f3[tr]), average_precision_score(yt, f3[tr]), roc_auc_score(yt, mix[tr]), average_precision_score(yt, mix[tr])), flush=True)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(Xt, yt)
    s = m.predict_proba(X)[:, 1]
    # 交叉驗證分數用在 U（避免全資料模型對訓練 U 過擬合）：U 的分數取 oof
    s_out = s.copy(); s_out[np.where(tr)[0]] = oof
    out = {}
    for (k, j), v in zip(keys, s_out):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    json.dump(out, open(os.path.join(HERE, OUT_NAME), "w"))
    U = [(s_out[n], keys[n]) for n in range(len(keys)) if keys[n] not in cur and keys[n] not in P]
    U.sort(reverse=True)
    print("U 前 60 名分數：", [round(v, 3) for v, _ in U[:60:5]])
    print("U 分數 ≥ .5 / .3 / .2 / .1：%d / %d / %d / %d" % tuple(sum(v >= t for v, _ in U) for t in (0.5, 0.3, 0.2, 0.1)))
    # 選片（沒方框）的 PU 分數分布：若選片多為真，應高於 U
    C = [s[n] for n in range(len(keys)) if keys[n] in cur and keys[n] not in P]
    print("目前選片（無方框）PU 分數中位 %.3f；U 中位 %.4f" % (np.median(C), np.median([v for v, _ in U])))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2.json"))
