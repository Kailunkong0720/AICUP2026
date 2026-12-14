# -*- coding: utf-8 -*-
"""IR 混合：hotspot 用 A 模型的判斷，solar_panel 用 B 模型的面板。

fold 0 驗證顯示：1024 解析度的面板偵測比較好（solar_panel +0.04），但 640 的 hotspot 判斷比較好。
做法：每張 IR 圖先放 A 的 hotspot（hot >= HOT_T），再放 B 的面板（conf >= PANEL_CONF），
      B 的面板若和已放的 hotspot 重疊（IoU >= DUP_IOU）就略過，避免同一個模組送兩個類別。
輸出和 reclassify_hotspot.py 相同格式（每個物件有 hot、conf），build_submission / eval_official 可直接讀；
hotspot 物件 hot 設為原值，B 的面板 hot 設為 0。
用法：python hybrid_ir.py <A 的 _2stage.json> <B 的 _2stage.json> <輸出檔> [hot=0.02] [hot_color=X]
  hot_color：偽彩色 IR 用的 hotspot 門檻（測試集灰階與彩色的最佳門檻不同）
注意：輸出裡 A 的 hotspot 已經篩選過，build_submission 時 hotspot / hotspot_color 門檻要設成不高於這裡的值。
"""
import json, os, sys
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
PANEL_CONF = 0.65
DUP_IOU = 0.3


def poly(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def iou(a, b):
    i = a.intersection(b).area
    u = a.area + b.area - i
    return i / u if u > 0 else 0


def main(a_path, b_path, out, hot_t, hot_color=None):
    A = json.load(open(os.path.join(HERE, a_path), encoding="utf-8"))
    B = json.load(open(os.path.join(HERE, b_path), encoding="utf-8"))
    hot_color = hot_t if hot_color is None else hot_color
    res = {}
    for k in A:
        if "/IR/" not in k:
            res[k] = A[k]
            continue
        hots = [o for o in A[k] if o.get("hot", 0) >= (hot_color if o.get("color") else hot_t)]
        hp = [poly(o["points"]) for o in hots]
        objs = [dict(o) for o in hots]
        for o in B.get(k, []):
            if o["conf"] < PANEL_CONF:
                continue
            p = poly(o["points"])
            if any(iou(p, q) >= DUP_IOU for q in hp):
                continue
            objs.append(dict(o, hot=0.0))
        res[k] = objs
    json.dump(res, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote", out)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[4:])
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(opts.get("hot", 0.02)),
         float(opts["hot_color"]) if "hot_color" in opts else None)
