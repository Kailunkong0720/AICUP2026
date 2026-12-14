# -*- coding: utf-8 -*-
"""conan-gpu 12/01：測試域 noisy student（conan_nstudent_eval.py 離線模擬通過後的真實測試版；只產生分數檔，不出上傳檔）。
老師 = f3（rank dt_peak + rank PV-HSD YOLO11m + rank HSA R0，16,377 片彩色測試面板，和 base 選片無關）
→ 偽標籤：前 P 片 = 正、後 70% = 負、中間不用；影像依 sha256 分 2 半交叉擬合；學生 = ConvNeXt-Tiny 22k（同模擬配方 4 輪）；3 seed 排名平均。
輸入 = conan_aicup_eval.npz 的 Xt（hotspot_cls.make_input 64×96，同 pvpanel 的測試輸入）。
輸出 work/conan_nstudent_P<P>_scores.json（{影像: {面板序號: 分數}}，同其他分數檔），再印出 CX80 之後的前 20 片和 CX 81–100 / V2P20 的重疊。
用法：python conan_nstudent_test.py [P=600] [seeds=0,1,2]
"""
import hashlib, json, os, sys
import numpy as np
from mix_scores import pct_rank
import conan_nstudent_eval as E
import conan_pvpanel_train as T

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["dt_dt_peak_scores.json", "conan_pvhsd_max_scores.json", "conan_hsa_r0_scores.json"]


def main(P, seeds):
    e = np.load(E.EVAL); X, tkeys = e["Xt"], e["tkeys"]
    kj = [str(k).rsplit("|", 1) for k in tkeys]
    F = [json.load(open(os.path.join(HERE, f))) for f in FIELDS]
    f3 = sum(pct_rank(np.array([x[k][j] for k, j in kj])) for x in F) / len(F)
    o = np.argsort(-f3, kind="stable"); rk = np.empty(len(f3), int); rk[o] = np.arange(len(f3))
    lab = np.full(len(f3), -1); lab[rk < P] = 1; lab[rk >= int(0.3 * len(f3))] = 0
    half = np.array([int(hashlib.sha256(k.encode()).hexdigest(), 16) % 2 for k, _ in kj])
    print("測試彩色面板 %d、影像 %d；偽標籤正 %d、負 %d；兩半面板 %s" % (len(f3), len(set(k for k, _ in kj)), (lab == 1).sum(), (lab == 0).sum(), np.bincount(half)), flush=True)
    acc = []
    for sd in seeds:
        st = np.zeros(len(f3))
        for h in (0, 1):
            st[half == 1 - h] = E.train_predict(X, lab, np.where(half == h)[0], np.where(half == 1 - h)[0], 4, seed=h + 10 * sd)
        acc.append(pct_rank(st)); print("seed %d 完成；和 f3 的 Spearman %.3f" % (sd, np.corrcoef(pct_rank(st), f3)[0, 1]), flush=True)
    s = np.mean(acc, 0)
    if len(acc) > 1:
        print("seed 間相關：%s" % np.round(np.corrcoef(acc)[np.triu_indices(len(acc), 1)], 3))
    out = os.path.join(HERE, "conan_nstudent_P%d_scores.json" % P); T.to_json(tkeys, s, out); print("→ %s" % out, flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("P", 600)), tuple(int(x) for x in o.get("seeds", "0,1,2").split(",")))
