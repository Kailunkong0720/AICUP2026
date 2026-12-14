# -*- coding: utf-8 -*-
"""EO crack（與面板）在指定 fold 上的官方 TIoU：比較不同 EO 模型。

fold 0 沒有 crack；fold 1（G04）有 310 個 crack。crack 的多邊形用舊的化簡方式（infer.to_polygon，
10/18 實驗：新凸包讓 crack 0.970 → 0.957），面板用凸包。
用法：python crack_eval.py <fold> <run1> [<run2> ...]
"""
import json, os, sys
import cv2
import numpy as np
from ultralytics import YOLO
import official_metric as M
from infer import image_list, to_polygon
from geo_eo import hull

HERE = os.path.dirname(os.path.abspath(__file__))


def main(fold, runs):
    ids = json.load(open(os.path.join(HERE, "folds.json")))[fold]
    gt = M.load_train_gt(ids, ("EO",))
    kp = [("train/EO/image/%s.jpg" % i, p) for i, p in image_list("val", "EO", fold)]
    print("fold %s：%d 張 EO，crack GT %d" % (fold, len(kp), sum(o["label"] == "crack" for v in gt.values() for o in v)))
    for run in runs:
        model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))
        pred = {}
        for key, path in kp:
            r = model.predict(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), imgsz=1280, conf=0.05,
                              iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
            objs = []
            if r.masks is not None:
                for xy, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    if len(xy) < 3:
                        continue
                    if int(k) == 1 and c >= 0.5:
                        objs.append({"label": "crack", "points": to_polygon(xy)})
                    elif int(k) == 0 and c >= 0.65:
                        objs.append({"label": "solar_panel", "points": hull(xy).tolist()})
            pred[key] = objs
        _, per = M.f1_tiou(pred, gt)
        print("%-16s crack %.4f  solar_panel %.4f  (crack 預測 %d)" % (run, per.get("crack", 0), per.get("solar_panel", 0),
              sum(o["label"] == "crack" for v in pred.values() for o in v)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
