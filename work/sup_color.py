# -*- coding: utf-8 -*-
"""12/2 主線：彩色測試域「監督式」熱點模型（使用者 12/2 00:10 同意：排行榜反推的已知集與批次結果可當訓練標籤）。
標籤（優先序：方框 > 批次 > 已知集；權重 = 排行榜實測真比例的信心）：
  正例：方框面板（sq_cnn_hits_r2_f，w 1）、已知真 KT（w 1）、PU20 加片（約 65% 真，w .6）、PU60 加片（約 73% 真，w .7）
  負例：已知假 KF（w .7）、V2P20（約全假，w 1）、PU40_HN9（約 1/9 真，w 1）、R2_F3OUT20（約 25% 真，w .7）、
        RM50 / RM80 拿掉的 80 片（約 80% 假，w .8）、CX 第 81–140 片（約 10% 真，w .85）
  未標記：其餘彩色面板當弱負例（w .05）
特徵：pu_marker.features（206 個）。模型：HistGB，影像分組 5 折 OOF。
評估：OOF AUC（已標記）、KT vs KF、同 mix 名次分層內的 KT vs KF AUC（看是否只學回 mix）
輸出：work/sup_color_scores.json
用法：python sup_color.py [version=1|2]（1 = SUPADD20 用的第 1 版 → sup_color_scores.json；2 = 加 SUPADD20 / SUPRM37 標籤 → sup_color2_scores.json；3 = 再加 SUPADD40 → sup_color3_scores.json；4 = 再加 SUPADD60 → sup_color4_scores.json；5 = 再加 SUPADD90 → sup_color5_scores.json）
"""
import json, os
import numpy as np
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
import pu_marker as PM

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
import sys as _sys
OUT_NAME = next((a.split("=", 1)[1] for a in _sys.argv[1:] if a.startswith("out=")), None)
PRE = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"


def diff(d, sel, by, a, b):
    """b 相對 a 的彩色 hotspot 增加（加片）與減少（拿掉）"""
    A_ = color_hot(json.load(open(os.path.join(ROOT, a), encoding="utf-8")), d, sel, by)[0]
    B_ = color_hot(json.load(open(os.path.join(ROOT, b), encoding="utf-8")), d, sel, by)[0]
    return B_ - A_, A_ - B_


def main(version=2):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    import syn_eval
    d, keys, sel, by = color_base.load()
    X, names, img = PM.features(d, keys, sel)
    _, _, _, _, _, KT, KF = syn_eval.known()
    M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
    lab = {}
    def put(S, y, w, force=False):
        for x in S:
            if force or x not in lab:
                lab[x] = (y, w)
    # 優先序由高到低寫入（先寫的不被覆蓋）
    put(M, 1, 1.0)
    put(diff(d, sel, by, "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_V2P20.json")[0], 0, 1.0)
    put(diff(d, sel, by, PRE + "PU40.json", PRE + "PU40_HN9.json")[0], 0, 1.0)
    put(diff(d, sel, by, PRE[:-1] + ".json", PRE + "F3OUT20.json")[0], 0, 0.7)
    put(diff(d, sel, by, PRE + "PU40.json", PRE + "PU40_RM80.json")[1], 0, 0.8)
    put(diff(d, sel, by, "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX140.json")[0], 0, 0.85)
    put(diff(d, sel, by, PRE[:-1] + ".json", PRE + "PU20.json")[0], 1, 0.6)
    put(diff(d, sel, by, PRE + "PU40_RM50.json", PRE + "PU60_RM50.json")[0], 1, 0.7)
    # 12/2 第 2 版：SUPADD20（約 65% 真）正例 w .65；SUPRM37 拿掉的 37 片（約 73% 真）正例 w .7；HC37 拿掉的（約 54% 真）不標
    if version >= 2:
        B = PRE + "PU80_RM80.json"
        put(diff(d, sel, by, B, PRE + "PU80_RM80_SUPADD20.json")[0], 1, 0.65)
        put(diff(d, sel, by, B, PRE + "PU80_RM80_SUPRM37.json")[1], 1, 0.7)
    if version >= 3:                       # SUPADD40 的新 20 片約 50% 真 → 正例 w .5
        put(diff(d, sel, by, PRE + "PU80_RM80_SUPADD20.json", PRE + "PU80_RM80_SUPADD40.json")[0], 1, 0.5)
    if version >= 4:                       # SUPADD60 的新 20 片約 57% 真 → 正例 w .55
        put(diff(d, sel, by, PRE + "PU80_RM80_SUPADD40.json", PRE + "PU80_RM80_SUPADD60.json")[0], 1, 0.55)
    if version >= 5:                       # SUPADD90 的新 30 片約 51% 真 → 正例 w .5
        put(diff(d, sel, by, PRE + "PU80_RM80_SUPADD60.json", PRE + "PU80_RM80_SUPADD90.json")[0], 1, 0.5)
    put(KT, 1, 1.0); put(KF, 0, 0.7)
    y = np.array([lab[x][0] if x in lab else 0 for x in keys]); w = np.array([lab[x][1] if x in lab else 0.05 for x in keys])
    L = np.array([x in lab for x in keys])
    print("已標記 %d（正 %d / 負 %d），未標記弱負例 %d" % (L.sum(), y[L].sum(), (1 - y[L]).sum(), (~L).sum()), flush=True)
    oof = np.zeros(len(keys))
    for a, b in GroupKFold(5).split(X, y, img):
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
        m.fit(X[a], y[a], sample_weight=w[a]); oof[b] = m.predict_proba(X[b])[:, 1]
    print("OOF AUC（已標記）%.3f" % roc_auc_score(y[L], oof[L]))
    kk = np.array([(x in KT or x in KF) and x not in M for x in keys]); yk = np.array([1 if x in KT else 0 for x in keys])
    mix = X[:, names.index("mix")]; PU = json.load(open(os.path.join(HERE, "pu_marker_scores.json")))
    pu = np.array([PU[k][str(j)] for k, j in keys])
    print("KT vs KF（無方框）：sup %.3f ｜ PU %.3f ｜ mix %.3f" % (roc_auc_score(yk[kk], oof[kk]), roc_auc_score(yk[kk], pu[kk]), roc_auc_score(yk[kk], mix[kk])))
    # 同 mix 名次分層：在 kk 內依 mix 分 5 層，各層內 AUC 平均
    idx = np.where(kk)[0]; q = np.quantile(mix[idx], [0, .2, .4, .6, .8, 1.0])
    rs = {"sup": [], "PU": []}
    for a_, b_ in zip(q[:-1], q[1:]):
        s = idx[(mix[idx] >= a_) & (mix[idx] <= b_)]
        if 0 < yk[s].sum() < len(s):
            rs["sup"].append(roc_auc_score(yk[s], oof[s])); rs["PU"].append(roc_auc_score(yk[s], pu[s]))
    print("mix 分層內 KT vs KF 平均 AUC：sup %.3f ｜ PU %.3f（%d 層）" % (np.mean(rs["sup"]), np.mean(rs["PU"]), len(rs["sup"])))
    out = {}
    for (k, j), v in zip(keys, oof):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    fn = "sup_color_scores.json" if version == 1 else "sup_color%d_scores.json" % version
    fn = OUT_NAME or fn                                   # out=（12/2 fork 重現用；預設不變）
    json.dump(out, open(os.path.join(HERE, fn), "w"))
    print("→ work/" + fn)


if __name__ == "__main__":
    import sys
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("version", 2)))
