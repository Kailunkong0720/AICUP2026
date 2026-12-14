# -*- coding: utf-8 -*-
"""IR solar_panel 外框改用「放大推論」的結果（同一個 IR 模型，640 訓練，推論時 imgsz 放大）。
10/20 val（104 張）：640 0.8662、960 0.8723、1280 0.8772。
只改 label == solar_panel 的 IR 物件（和新外框 IoU ≥ 0.5 才換），hotspot 物件完全不動
（10/19 教訓：用 1024 模型同時改 IR 外框，hotspot 掉 0.01）；面板數量不變。
用法：python ir_upscale_apply.py <來源提交檔> <輸出檔> [imgsz=1280] [run=IR]
"""
import glob, json, os, subprocess, sys
import cv2
import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO
from infer import to_polygon_v2
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def iou(a, b):
    a, b = Polygon(a).buffer(0), Polygon(b).buffer(0)
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


def main(src, out, imgsz=1280, run="IR", gray_only=False):
    """gray_only：只改灰階 IR 影像（val 只驗證過灰階；彩色測試圖沒有驗證）。"""
    cache = os.path.join(HERE, "irpolys_test_%s_%d.json" % (run, imgsz))
    if os.path.exists(cache):
        P = json.load(open(cache))
    else:
        model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))
        P = {}
        for f in sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", "IR", "image", "*.jpg"))):
            img = normalize_ir(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR))
            r = model.predict(img, imgsz=imgsz, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
            polys = []
            if r.masks is not None:
                for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()):
                    if c >= 0.5 and len(xy) >= 3:
                        p = to_polygon_v2(xy, "IR")
                        if p:
                            polys.append(p)
            P["test/IR/image/" + os.path.basename(f)] = polys
        json.dump(P, open(cache, "w"))
    sub = json.load(open(os.path.join(ROOT, src), encoding="utf-8"))
    hit = keep = 0
    ious = []
    color_keys = set()
    if gray_only:
        d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
        color_keys = {k for k, v in d.items() if any(o.get("color") for o in v)}
    for k, objs in sub.items():
        if "/IR/" not in k or k in color_keys:
            continue
        cand = P.get(k, [])
        for o in objs:
            if o["label"] != "solar_panel":
                continue
            best, q = 0.0, None
            for c in cand:
                v = iou(o["points"], c)
                if v > best:
                    best, q = v, c
            if best >= 0.5:
                o["points"] = [[round(float(x), 1), round(float(y), 1)] for x, y in q]
                hit += 1; ious.append(best)
            else:
                keep += 1
    json.dump(sub, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print("IR solar_panel：換成 %d 放大推論外框 %d 片（和原外框 IoU 中位數 %.3f）、保留原外框 %d 片；hotspot 不動"
          % (imgsz, hit, float(np.median(ious)) if ious else 0, keep))
    subprocess.run([sys.executable, os.path.join(ROOT, "author-kit_1012", "make_submission.py"), "--check",
                    os.path.join(ROOT, out)], env=dict(os.environ, PYTHONUTF8="1"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], int(o.get("imgsz", 1280)), o.get("run", "IR"), o.get("gray") == "1")
