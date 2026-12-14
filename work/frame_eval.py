# -*- coding: utf-8 -*-
"""整張圖 VLM（vlm_frame.py）在排行榜已知面板上的區分力，和既有判斷者比較（11/4）。
只用有跑到的影像中的已知真 / 已知假面板；AUC（已知真 vs 已知假）。另列主版本 mix 分數與隨機。
注意：已知集合偏向主版本的邊界面板，只用來「篩選」，不拿來改選片。
用法：python frame_eval.py [side=side_vlm_frame_q38_sub30.json]
"""
import os, sys, json
import numpy as np
import screen
from hotspot_cls import auc
from vlm_frame import known_sets

HERE = os.path.dirname(os.path.abspath(__file__))


def main(side):
    C = screen._load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    fs = json.load(open(os.path.join(HERE, side), encoding="utf-8"))
    val = {(k.rsplit("|", 1)[0], int(k.rsplit("|", 1)[1])): float(np.mean(list(v.values()))) for k, v in fs["values"].items()}
    kt, kf = known_sets()
    pan = [kj for kj in val if kj in kt or kj in kf]
    y = np.array([kj in kt for kj in pan], int)
    print("影像 %d 張、面板 %d 片；其中已知真 %d、已知假 %d" % (len({k for k, _ in val}), len(val), y.sum(), len(y) - y.sum()))
    rows = {"vlm_frame": np.array([val[kj] for kj in pan])}
    for f in ("mix",):
        rows[f] = np.array([sel[k][j][f] for k, j in pan])
    for f in ("vlm_avg", "vlm8_avg", "vlmI_avg3", "q38_avg3", "hot_cc", "an_knn", "hot_pdg"):
        if f in d[pan[0][0]][pan[0][1]]:
            rows[f] = np.array([d[k][j][f] for k, j in pan], float)
    rows["random"] = np.random.RandomState(0).rand(len(pan))
    for f, v in rows.items():
        print("  %-10s AUC %.3f" % (f, auc(y, v)))
    s = rows["vlm_frame"]
    print("vlm_frame > 0 的已知面板：真 %d / 假 %d；= 0：真 %d / 假 %d" % (
        ((s > 0) & (y == 1)).sum(), ((s > 0) & (y == 0)).sum(), ((s == 0) & (y == 1)).sum(), ((s == 0) & (y == 0)).sum()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("side", "side_vlm_frame_q38_sub30.json"))
