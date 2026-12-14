# -*- coding: utf-8 -*-
"""[fork-3] 12/01 晚：以「方框面板」當彩色測試域正例，評估現有各訊號的 AUC（主線交辦；只評估、不出候選檔）。
正例：work/sq_cnn_hits_r2_f.json（第 2 輪方框 CNN 過濾後）的命中點，用 sq_cnn_add.panels 同規則指派面板（有號距離最大、≥ −4 px）。
對照：最新最高檔（R2）中未選、且沒有方框的彩色面板。
兩種正例：(a) 全部方框面板；(b) 只取「方框訊號出現前（CX80_CL）沒被選」的方框面板 —— 不受 mix / f3 選片偏差影響。
指標：AUC（Mann–Whitney）、正例落在對照分布前 10% 的比例。
用法：python fork3_sq_auc.py
"""
import json, os
import numpy as np
import color_base
from fs_eval import color_hot
from mix_scores import pct_rank
import sq_cnn_add

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
R2 = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2.json"
PRE = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL.json"
FIELDS = {"dt_peak": "dt_dt_peak_scores.json", "dt_p99": "fork3_dt_p99_scores.json", "PV-HSD": "conan_pvhsd_max_scores.json",
          "HSA R0": "conan_hsa_r0_scores.json", "pvpanel_all": "conan_pvpanel_all_scores.json", "pvpanel_v2": "conan_pvpanel_v2_scores.json",
          "MuSc top5": "fork2_musc_top5_scores.json", "MuSc": "fork2_musc_scores.json", "l11": "fork2_pvhsd_l11_max_scores.json",
          "PV-HSD p2": "main_pvhsd_p2_max_scores.json", "PV-HSD v1": "main_pvhsd_v1_max_scores.json"}


def auc(pos, neg):
    allv = np.concatenate([pos, neg]); r = np.empty(len(allv)); o = np.argsort(allv, kind="stable"); r[o] = np.arange(1, len(allv) + 1)
    # 同分取平均名次
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r); r = sums[inv] / cnt[inv]
    n1 = len(pos); return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg)))


def main():
    d, keys, sel, by = color_base.load()
    H = json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json")))
    SQ = set(sq_cnn_add.panels(H, sel, by))
    cur, _ = color_hot(json.load(open(os.path.join(ROOT, R2), encoding="utf-8")), d, sel, by)
    pre, _ = color_hot(json.load(open(os.path.join(ROOT, PRE), encoding="utf-8")), d, sel, by)
    idx = {x: n for n, x in enumerate(keys)}
    posA = [idx[x] for x in SQ if x in idx]; posB = [idx[x] for x in SQ if x in idx and x not in pre]
    neg = [n for n, x in enumerate(keys) if x not in cur and x not in SQ]
    S = {nm: np.array([json.load(open(os.path.join(HERE, f)))[k][str(j)] for k, j in keys], float) for nm, f in FIELDS.items()}
    S["mix"] = np.array([sel[k][j]["mix"] for k, j in keys], float)
    S["hot_pdg"] = np.array([d[k][j].get("hot_pdg", np.nan) for k, j in keys], float)
    S["an_knn"] = np.array([d[k][j].get("an_knn", np.nan) for k, j in keys], float)
    S["f3"] = (pct_rank(S["dt_peak"]) + pct_rank(S["PV-HSD"]) + pct_rank(S["HSA R0"])) / 3
    S["f4"] = (3 * S["f3"] + pct_rank(S["pvpanel_all"])) / 4
    print("方框面板 %d（R2 已選 %d；CX80_CL 時未選 %d）｜對照 = R2 未選且無方框 %d" % (len(posA), sum(keys[n] in cur for n in posA), len(posB), len(neg)))
    print("%-12s %8s %8s %12s %12s" % ("訊號", "AUC(a)", "AUC(b)", "前10%(a)", "前10%(b)"))
    rows = []
    for nm, v in S.items():
        v = np.nan_to_num(v, nan=np.nanmin(v[np.isfinite(v)]) - 1)
        q90 = np.percentile(v[neg], 90)
        rows.append((nm, auc(v[posA], v[neg]), auc(v[posB], v[neg]), float((v[posA] > q90).mean()), float((v[posB] > q90).mean())))
    for r in sorted(rows, key=lambda r: -r[2]):
        print("%-12s %8.3f %8.3f %12.2f %12.2f" % r)


if __name__ == "__main__":
    main()
