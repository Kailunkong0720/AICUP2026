# -*- coding: utf-8 -*-
"""灰階 IR 中「遠拍密集」的圖（面板數 >= DENSE）也改用局部熱斑分數決定 hotspot。

依據：官方 fold 0（G02，灰階、遠拍密集）上熱斑分數 AUC 0.999、hotspot 0.685，遠勝分類器 0.438；
測試集有 73 張這類灰階圖。一般灰階圖維持分類器（也保住根因文字的成因類別覆蓋）。
用法：python dense_gray_spot.py <輸入 _2stage 檔（彩色已處理）> <輸出檔> [spot=11.61] [dense=40]
"""
import json, os, sys
from spot_score import spot_score, luminance

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PANEL_CONF = 0.65


def main(src, out, thr, dense):
    d = json.load(open(os.path.join(HERE, src), encoding="utf-8"))
    n_img = n_hot = n_before = 0
    for k, v in d.items():
        if "/IR/" not in k or not v or v[0].get("color"):
            continue
        if sum(o["conf"] >= PANEL_CONF for o in v) < dense:
            continue
        n_img += 1
        g = luminance(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        for o in v:
            n_before += o["hot"] >= 0.8
            o["hot_cls"] = o["hot"]
            o["spot"] = spot_score(g, o["points"])
            o["hot"] = 1.0 if o["spot"] >= thr else 0.0
            n_hot += o["hot"] == 1.0
    json.dump(d, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote %s：密集灰階圖 %d 張，hotspot 由分類器的 %d 個改為熱斑分數的 %d 個" % (out, n_img, n_before, n_hot))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], float(opts.get("spot", 11.61)), int(opts.get("dense", 40)))
