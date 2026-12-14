# -*- coding: utf-8 -*-
"""模擬彩色 YOLO（train_sim_color.py）對真實彩色測試圖評分（10/29）。
每張彩色測試圖整張推論（原始彩色輸入，conf 0.01），面板分數 = 中心落在該面板外框內的 hotspot 偵測最高信心（沒有 = 0）。
輸出 side_hot_simc.json（格式同 side_vlm_fs.json，可直接用 fs_eval.py fs=side_hot_simc.json 篩選）。
用法：python sim_color_score.py [run=IRc_sim] [imgsz=640]
"""
import json, os, sys
import numpy as np
import cv2
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(run, imgsz, conf=0.01):
    model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))
    hot_id = [i for i, n in model.names.items() if n == "hotspot"][0]
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    keys = sorted(k for k, v in d.items() if "/IR/" in k and any(o.get("color") for o in v))
    vals, ndet = {}, 0
    for k in keys:
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        r = model.predict(img, imgsz=imgsz, conf=conf, classes=[hot_id], max_det=1000, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
        ndet += len(confs)
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        for j, o in enumerate(d[k]):
            if not o.get("color"):
                continue
            poly = np.asarray(o["points"], np.float32)
            s = 0.0
            for x, y, c in zip(cx, cy, confs):
                if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
                    s = max(s, float(c))
            vals["%s|%d" % (k, j)] = {"0": round(s, 7)}
    json.dump({"field": "hot_simc", "sets": [0], "values": vals}, open(os.path.join(HERE, "side_hot_simc.json"), "w", encoding="utf-8"))
    v = np.array([x["0"] for x in vals.values()])
    print("彩色面板 %d 片；hotspot 偵測 %d 個；分數 > 0 的面板 %d、> 0.25 %d、> 0.5 %d" % (len(v), ndet, (v > 0).sum(), (v > 0.25).sum(), (v > 0.5).sum()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("run", "IRc_sim"), int(o.get("imgsz", 640)), float(o.get("conf", 0.01)))
