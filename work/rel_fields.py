# -*- coding: utf-8 -*-
"""把分數轉成「同一張圖內的相對分數」：(分數 - 該圖中位數) / 該圖 MAD（穩健標準差）。

kNN 異常偵測（同圖相對）在排行榜 +0.005，表示去掉「整張圖偏高 / 偏低」的影響有幫助。
VLM 分數是逐片獨立判斷的，整張圖對比度、日照漸層會讓同一張圖的分數一起偏高。
用法：python rel_fields.py vlm_avg,vlm8_avg,vlmI_avg3   -> 加上 <欄位>_rel（只處理彩色面板，寫回 preds_test_tta.json）
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    path = os.path.join(HERE, "preds_test_tta.json")
    d = json.load(open(path, encoding="utf-8"))
    fields = sys.argv[1].split(",")
    for k, v in d.items():
        v = [o for o in v if o.get("color")]
        if len(v) < 4:
            continue
        for f in fields:
            s = np.array([o[f] for o in v], float)
            # VLM 機率很多貼近 0 / 1，先轉 logit 再算相對值
            if s.min() >= 0 and s.max() <= 1:
                s = np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4)))
            med = np.median(s)
            mad = np.median(np.abs(s - med)) + 0.1
            for o, x in zip(v, (s - med) / mad):
                o[f + "_rel"] = round(float(x), 4)
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote", ",".join(f + "_rel" for f in fields))
