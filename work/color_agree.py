# -*- coding: utf-8 -*-
"""在彩色測試面板上，比較各分類器和 VLM（4B + 8B）判斷的一致度。

動機：G02 是灰階，分類器在 G02 進步不一定帶到彩色測試圖（cnxB：G02 +0.18，排行榜反而 -0.04）。
已知三個分類器「彩色前 1100 名和 VLM 的重疊」與排行榜 hotspot 完全同序
（cnxB 368→0.442、ResNet18 399→0.458、ConvNeXt 452→0.483），可當作彩色表現的參考指標。
用法：python color_agree.py name1 name2 ...   （分類器名稱，對應 runs/hotspot_cls_<name>.pt）
"""
import json, os, sys
import numpy as np
import torch
import hotspot_cls as H
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
N = 1100


def main(names):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    keys = [k for k, v in d.items() if v and v[0].get("color")]
    items = [o for k in keys for o in d[k]]
    vlm = (pct_rank(np.array([o["vlm_avg"] for o in items])) + pct_rank(np.array([o["vlm8_avg"] for o in items]))) / 2
    vtop = set(np.argsort(-vlm)[:N])
    cache = {}
    print("%-22s %s" % ("classifier", "彩色前 %d 名和 VLM 重疊" % N))
    for name in names:
        size = H.crop_of(name)
        if size not in cache:
            H.set_crop(*size)
            X = []
            for k in keys:
                gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
                med, std = H.image_stats(gray, [o["points"] for o in d[k]])
                X += [H.make_input(gray, o["points"], med, std) for o in d[k]]
            cache[size] = np.stack(X)
        m = H.load_classifier(name)
        s = H.predict(m, cache[size])
        del m
        torch.cuda.empty_cache()
        print("%-22s %d" % (name, len(set(np.argsort(-s)[:N]) & vtop)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
