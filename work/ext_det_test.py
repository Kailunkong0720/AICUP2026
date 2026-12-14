# -*- coding: utf-8 -*-
"""外部資料熱點偵測器 → 測試集 IR 面板分數（新的判斷者欄位，例如 det_ext）。

面板分數 = 中心點落在面板外框（points）內的 hot 框最高信心值；沒有 = 0。
偵測器學的是偽彩色 → 彩色測試圖直接用；灰階測試圖先用 ir_color.colorize 轉成偽彩色（固定色階，不隨機）。
先寫到 side_<field>.json，再用 merge_side.py 合併（避免和其他程式同時寫 preds_test_tta.json）。
用法：python ext_det_test.py run=ext_hot_m [field=det_ext] [imgsz=640] [tiles=0|2] [cls=0 | 0,1（hot + diode 等）]
"""
import json, os, sys
import cv2
import numpy as np
from ultralytics import YOLO
import ir_color
from vlm_hotspot import image_path
from ext_det_eval import detect

HERE = os.path.dirname(os.path.abspath(__file__))


class _Fixed:
    """colorize 的色階固定在中間值（10~70、210~255 的中點），測試時不要隨機。"""
    @staticmethod
    def uniform(a, b):
        return (a + b) / 2


class _Range:
    """colorize 的色階指定為 (lo, hi)：第一次呼叫回傳 lo、第二次回傳 hi。"""
    def __init__(self, lo, hi):
        self.v = [lo, hi]

    def uniform(self, a, b):
        return self.v.pop(0)


def remap(img, lo, hi):
    """測試圖背景塗黑 → 色階只拉在面板上，面板佔滿黃～白（外部訓練圖的面板多在中段橘色，熱點才是白）。
    先轉回灰階（測試集調色盤的反轉），再把面板亮度的 1%～99.5% 對到調色盤的 lo～hi，讓正常面板落在中段。"""
    g = ir_color.normalize_ir(img)
    return ir_color.colorize(g, rng=_Range(lo, hi))


def main(run, field="det_ext", imgsz=640, tiles=0, classes=(0,), rng_lohi=None, w="best"):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    model = YOLO(os.path.join(HERE, "runs", run, "weights", w + ".pt"))
    side, n_img = {}, 0
    for k, v in d.items():
        if "/IR/" not in k or not v:
            continue
        img = cv2.imdecode(np.fromfile(image_path(k), np.uint8), cv2.IMREAD_COLOR)
        color = any(o.get("color") for o in v)
        if rng_lohi:
            img = remap(img, *rng_lohi)
        elif not color:
            img = ir_color.colorize(img, rng=_Fixed)
        xy, cf, cl = detect(model, img, imgsz, tiles)
        keep = np.isin(cl, classes)
        xy, cf = xy[keep], cf[keep]
        side[k] = []
        for o in v:
            poly = np.asarray(o["points"], np.float32)
            s = 0.0
            for (x, y), c in zip(xy, cf):
                if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
                    s = max(s, float(c))
            side[k].append(round(s, 4))
        n_img += 1
    values = [[k, j, s] for k, lst in side.items() for j, s in enumerate(lst)]     # merge_side.py 的格式
    json.dump({"field": field, "values": values}, open(os.path.join(HERE, "side_%s.json" % field), "w", encoding="utf-8"))
    col = [s for k, v in d.items() for o, s in zip(v, side.get(k, [])) if o.get("color")]
    print("IR 影像 %d 張；彩色面板 %d 片，偵測到熱點的 %d 片（>0.25：%d）" % (
        n_img, len(col), sum(s > 0 for s in col), sum(s > 0.25 for s in col)))
    print("wrote side_%s.json → python merge_side.py side_%s.json" % (field, field))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["run"], o.get("field", "det_ext"), int(o.get("imgsz", 640)), int(o.get("tiles", 0)),
         tuple(int(c) for c in o.get("cls", "0").split(",")),
         tuple(float(x) for x in o["remap"].split(",")) if "remap" in o else None, o.get("w", "best"))
