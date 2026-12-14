# -*- coding: utf-8 -*-
"""conan-gpu 12/01：比賽技巧離線驗證 ⑤ 集成方式（Kaggle 排名集成 / co-teaching「多方同意」）：同一組判斷者，平均 vs 幾何平均 vs 最小值 vs 投票。
上色訓練真標籤、fork3_tail_eval 指標；只評估。用法：python conan_combo_eval.py
"""
import numpy as np
from mix_scores import pct_rank
import fork3_tail_eval as FT
from conan_nstudent_eval import evaluate


def main():
    S, y, fold = FT.load(); R = {k: pct_rank(v) for k, v in S.items()}
    f3 = (R["dt"] + R["pvhsd"] + R["hsa_r0"]) / 3
    print("%-26s %6s %20s %8s %s" % ("分數", "AP", "fold AP 0/1/2", "尾段均", "T300K20 T300K50 T600K20 T600K50 T1000K20 T1000K50"))
    for names in (("dt", "pvhsd", "hsa_r0"), ("dt", "pvhsd", "hsa_r0", "pvpanel_v2")):
        M = np.column_stack([R[k] for k in names]); t = "f%d" % len(names)
        for nm, s in (("mean", M.mean(1)), ("geo", np.exp(np.log(np.clip(M, 1e-6, 1)).mean(1))), ("min", M.min(1)),
                      ("median", np.median(M, 1)), ("vote95", (M >= 0.95).sum(1) + M.mean(1))):
            evaluate("%s %s" % (t, nm), s, y, fold, f3)


if __name__ == "__main__":
    main()
