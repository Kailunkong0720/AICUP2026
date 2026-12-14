# -*- coding: utf-8 -*-
"""外擴 30% 切圖（含鄰居）的彩色共識分類器（10/22）。

灰階驗證：外擴模型在遠拍密集圖幾乎完美（G02 F1 0.995）；彩色測試圖也是遠拍密集（約 80 片 / 張），
而彩色上最準的判斷者 an_knn 也是「和鄰居比」。灰階外擴模型直接用在彩色無效（hot_m30_4），
所以改照 hot_consq 的做法：彩色共識偽標籤（hot_cnx、3 個 VLM、q38_avg3 都在前 3% = 正、都在後 50% = 負）
+ 灰階標註資料，只把切圖改成外擴 30%。不使用排行榜反推的面板（避免循環論證）。
輸出：hot_consm（2 seed 平均）、hot_ccm = mean(hot_cnx, hot_consm)（對應主版本的 hot_ccq）
用法：python cons_margin.py [margin=0.3] [seeds=0,1]
"""
import json, os, sys
import numpy as np
import torch
import hotspot_cls as H
from mix_scores import pct_rank
from color_cls import color_crops

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("hot_cnx", "vlm_avg", "vlm8_avg", "vlmI_avg3", "q38_avg3")
POS_PCT, NEG_PCT, NEG_RATIO = 0.97, 0.5, 8


def main(margin=0.3, seeds=(0, 1), field="hot_consm", cc="hot_ccm"):
    H.set_margin(margin)
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    items = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    R = np.stack([pct_rank(np.array([d[k][j][f] for k, j in items])) for f in FIELDS])
    pos = np.where((R >= POS_PCT).all(0))[0]
    neg = np.where((R < NEG_PCT).all(0))[0]
    neg = np.random.RandomState(0).choice(neg, min(len(neg), NEG_RATIO * len(pos)), replace=False)
    print("共識正樣本 %d、負樣本 %d（外擴 %.0f%%）" % (len(pos), len(neg), margin * 100), flush=True)
    allc = color_crops(d, items)
    Xc = np.stack([allc[items[i]] for i in pos] + [allc[items[i]] for i in neg])
    yc = np.array([1] * len(pos) + [0] * len(neg))
    X, y, _ = H.load_dataset()
    Xa, ya = np.concatenate([X, Xc]), np.concatenate([y, yc])
    Xall = np.stack([allc[t] for t in items])
    ps = []
    for s in seeds:
        model = H.fit(Xa, ya, np.ones(len(ya), bool), arch="convnext_tiny", lr=3e-4, seed=s)
        name = "all_%s_m%02d_s%d" % (field, round(margin * 100), s)
        torch.save(model.state_dict(), os.path.join(HERE, "runs", "hotspot_cls_%s.pt" % name))
        open(os.path.join(HERE, "runs", "hotspot_cls_%s.arch" % name), "w").write("convnext_tiny %d %d %g" % (H.CROP_W, H.CROP_H, margin))
        ps.append(H.predict(model, Xall))
    p = np.mean(ps, 0)
    print("兩個 seed 預測相關 %.3f" % np.corrcoef(ps[0], ps[1])[0, 1] if len(ps) > 1 else "")
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))   # 重新讀檔再寫
    for (k, j), v in zip(items, p):
        d[k][j][field] = round(float(v), 5)
        d[k][j][cc] = round(float((d[k][j]["hot_cnx"] + v) / 2), 5)
    tmp = os.path.join(HERE, "preds_test_tta.json.tmp")
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(tmp, os.path.join(HERE, "preds_test_tta.json"))
    print("wrote %s / %s" % (field, cc))


if __name__ == "__main__":
    # margin=0 + 環境變數 HOTSPOT_AUG=zoom 等 → 同 hot_consq 但換增強（field=hot_consz cc=hot_ccz）
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(float(o.get("margin", 0.3)), tuple(int(x) for x in o.get("seeds", "0,1").split(",")),
         o.get("field", "hot_consm"), o.get("cc", "hot_ccm"))
