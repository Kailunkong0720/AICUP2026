# -*- coding: utf-8 -*-
"""分類器的 fold ensemble（Kaggle 常見做法）：GroupKFold 每一折各訓練一個 ConvNeXt，
測試時把各折模型（+ 全資料模型）的預測平均，比單一全資料模型穩定。
用法：python fold_ens.py of0_cnx,of1_cnx,of2_cnx,of3_cnx,all_cnx field=hot_cnx_f5
      -> 測試集所有 IR 面板（有 hot 欄位的）加上 field（寫回 preds_test_tta.json），並印出各模型間的相關
"""
import json, os, sys
import numpy as np
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(names, field):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    keys = [k for k, v in d.items() if "/IR/" in k and v and any("hot" in o for o in v)]
    preds = []
    for name in names:
        m = H.load_classifier(name)
        out = []
        for k in keys:
            v = [o for o in d[k] if "hot" in o]
            gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            med, std = H.image_stats(gray, [o["points"] for o in v])
            X = np.stack([H.make_input(gray, o["points"], med, std) for o in v])
            out.append(H.predict(m, X))
        preds.append(np.concatenate(out))
        print("predicted", name, flush=True)
    P = np.stack(preds)
    print("各模型預測的相關係數：\n", np.round(np.corrcoef(P), 3))
    avg = P.mean(0)
    i = 0
    for k in keys:
        for o in d[k]:
            if "hot" in o:
                o[field] = round(float(avg[i]), 5)
                i += 1
    json.dump(d, open(os.path.join(HERE, "preds_test_tta.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote", field, i)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1].split(","), opts.get("field", "hot_cnx_f5"))
