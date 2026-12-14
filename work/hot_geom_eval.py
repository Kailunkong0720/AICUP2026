# -*- coding: utf-8 -*-
"""hotspot 外框是否和一般面板外框有系統性差異（標註習慣）：
用正式 IR 模型（runs/IR，訓練時排除 val_ids）在 val_ids 影像上偵測面板（640、rect × 1.02，和正式流程相同），
和 GT 配對後，分別看 GT 是 hotspot / solar_panel 的面板：配對 IoU、預測面積 / GT 面積、最佳放大倍數。
若 hotspot 面板的最佳倍數明顯不同，就只對 hotspot 外框做縮放（不動 solar_panel）。
用法：python hot_geom_eval.py
"""
import json, os
import cv2
import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO
import official_metric as M
from infer import image_list, to_polygon_v2
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))


def scale(p, s):
    p = np.asarray(p, float); c = p.mean(0)
    return c + (p - c) * s


def iou(a, b):
    a, b = Polygon(a).buffer(0), Polygon(b).buffer(0)
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


def main():
    model = YOLO(os.path.join(HERE, "runs", "IR", "weights", "best.pt"))
    items = image_list("val", "IR", None)
    gt = M.load_train_gt([i for i, _ in items], ("IR",))
    rows = []
    for i, path in items:
        k = "train/IR/image/%s.jpg" % i
        img = normalize_ir(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR))
        r = model.predict(img, imgsz=640, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
        P = []
        if r.masks is not None:
            for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()):
                if c >= 0.5 and len(xy) >= 3:
                    p = to_polygon_v2(xy, "IR")
                    if p:
                        P.append(np.asarray(p))
        for o in gt[k]:
            g = np.asarray(o["points"], float)
            if len(g) < 3:
                continue
            best, bp = 0, None
            for p in P:
                v = iou(p, g)
                if v > best:
                    best, bp = v, p
            if best >= 0.5:
                rows.append((o["label"], best, Polygon(bp).area / max(Polygon(g).buffer(0).area, 1e-6),
                             [iou(scale(bp, s), g) for s in (0.96, 0.98, 1.0, 1.02, 1.04, 1.06)]))
    for lab in ("solar_panel", "hotspot"):
        R = [r for r in rows if r[0] == lab]
        if not R:
            continue
        sc = np.mean([r[3] for r in R], 0)
        print("%-12s 配對 %4d 片：IoU 平均 %.4f、預測/GT 面積比中位數 %.3f；縮放 0.96/0.98/1.00/1.02/1.04/1.06 平均 IoU = %s"
              % (lab, len(R), np.mean([r[1] for r in R]), np.median([r[2] for r in R]), " / ".join("%.4f" % x for x in sc)))


if __name__ == "__main__":
    main()
