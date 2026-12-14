# -*- coding: utf-8 -*-
"""把同一個 VLM 的多輪 TTA 分數平均成一個欄位（寫回 preds_test_tta.json）。
用法：python avg_fields.py glm_avg=glm,glm_f,glm_p6 [mis_avg=mis,mis_f,mis_p6 ...]
只處理所有來源欄位都存在的面板。
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    path = os.path.join(HERE, "preds_test_tta.json")
    d = json.load(open(path, encoding="utf-8"))
    for spec in sys.argv[1:]:
        out, src = spec.split("=")
        src = src.split(",")
        n = 0
        for v in d.values():
            for o in v:
                if all(f in o for f in src):
                    o[out] = round(float(np.mean([o[f] for f in src])), 5)
                    n += 1
        print("%s = mean(%s)：%d 片" % (out, ",".join(src), n))
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False)
