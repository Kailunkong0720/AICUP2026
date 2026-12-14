# -*- coding: utf-8 -*-
"""灰階 IR hotspot 試探：在已選好的預測檔上「只加不減」或「重選」灰階 hotspot。

灰階測試圖的 hotspot 一直用最舊的 ResNet18（>= 0.8，102 個）。新分類器（hot_big8，ConvNeXt-22k/Small 8 模型）
在灰階 G02 上 0.536 → 0.685，而灰階測試圖和驗證同樣是灰階，這次的進步比較可能帶到排行榜。
  add=N   ：原本 102 個全部保留，再加 hot_big8 最高的 N 個（只加不減 → 不會讓文字類別消失）
用法：python gray_add.py <輸入 sel 檔> <輸出 sel 檔> add=50 [field=hot_big8]
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    n, field = int(opts.get("add", 50)), opts.get("field", "hot_big8")
    d = json.load(open(os.path.join(HERE, src), encoding="utf-8"))
    items = [o for k, v in d.items() if "/IR/" in k for o in v if "hot" in o and not o.get("color")]
    old = [o for o in items if o["hot"] >= 0.8]
    pool = sorted([o for o in items if o["hot"] < 0.8], key=lambda o: -o[field])[:n]
    for o in pool:
        o["hot_cls_gray"] = o["hot"]
        o["hot"] = 1.0
    json.dump(d, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("灰階 hotspot：原本 %d 個 + 新增 %d 個（%s 最高；新增者的分數 %.3f～%.3f）"
          % (len(old), len(pool), field, pool[-1][field], pool[0][field]))
