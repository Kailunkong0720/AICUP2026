# -*- coding: utf-8 -*-
"""以已訓練的共識分類器替測試集偽彩色面板評分，批次方式與 consensus_cls.py 訓練後的評分相同（全部面板接續、每批 512 片）。
fold_ens.py 逐張影像推論，批次組成不同，分數會有小於 0.005 的浮點差，足以改變低分面板的百分位名次。
用法：python cons_score.py all_consq_s0 field=hot_consq_s0"""
import json, os, sys
import numpy as np
import hotspot_cls as H
from color_cls import color_crops

HERE = os.path.dirname(os.path.abspath(__file__))


def main(name, field):
    p = os.path.join(HERE, "preds_test_tta.json"); d = json.load(open(p, encoding="utf-8"))
    items = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    m = H.load_classifier(name); C = color_crops(d, items)
    for (k, j), v in zip(items, H.predict(m, np.stack([C[t] for t in items]))): d[k][j][field] = round(float(v), 5)
    json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False); print("wrote", field, len(items))


if __name__ == "__main__":
    main(sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]).get("field", sys.argv[1]))
