# -*- coding: utf-8 -*-
"""conan-gpu 12/01：pvpanel v3 vs v2 的離線比較（上色訓練集真標籤；fork3_tail_eval.py 的 load / ap / tail，不改它）。
事先固定的比較：v3 單獨 vs v2 單獨（V2P20 = v2 單獨直接選）、f4(v3) vs f4(v2)、dt+v3 vs dt+v2。
指標：AP（全部、三組場地）、尾段準度（拿掉 f3 前 T 後依組合取前 K 的命中率，T 300/600/1000 × K 20/50、三場地平均）。
用法：python conan_v3_eval.py [xc=runs/pvpanel_v3_split_s{0,1,2}_xc.npy 三 seed 平均]
"""
import os, sys
import numpy as np
from mix_scores import pct_rank
import fork3_tail_eval as FT

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    S, y, fold = FT.load()
    S["pvpanel_v3"] = np.mean([np.load(os.path.join(HERE, "runs", "pvpanel_v3_split_s%d_xc.npy" % s)) for s in range(3)], 0)
    R = {k: pct_rank(v) for k, v in S.items()}
    f3 = (R["dt"] + R["pvhsd"] + R["hsa_r0"]) / 3; N = len(y)
    combos = [("pvpanel_v2",), ("pvpanel_v3",), ("dt", "pvpanel_v2"), ("dt", "pvpanel_v3"),
              ("dt", "pvhsd", "hsa_r0"), ("dt", "pvhsd", "hsa_r0", "pvpanel_v2"), ("dt", "pvhsd", "hsa_r0", "pvpanel_v3")]
    print("%-34s %6s %20s %8s %s" % ("組合", "AP", "fold AP 0/1/2", "尾段均", "T300K20 T300K50 T600K20 T600K50 T1000K20 T1000K50"))
    for c in combos:
        s = sum(R[k] for k in c) / len(c)
        aps = [FT.ap(y[fold == f], s[fold == f]) for f in (0, 1, 2)]; tl = []
        for T in (300, 600, 1000):
            for K in (20, 50):
                v = []
                for f in (0, 1, 2):
                    m = fold == f; v.append(FT.tail(y[m], s[m], f3[m], int(round(T * m.sum() / N)), max(5, int(round(K * m.sum() / N)))))
                tl.append(np.mean(v))
        print("%-34s %6.3f %20s %8.3f %s" % ("+".join(c), FT.ap(y, s), " ".join("%.3f" % x for x in aps), np.mean(tl), " ".join("%.3f" % x for x in tl)))


if __name__ == "__main__":
    main()
