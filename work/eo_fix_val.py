# -*- coding: utf-8 -*-
"""在 fold 0 上驗證 eo_fix.py 的「只修結構性錯誤」規則（有 GT）：
old = EO_f0_strong 1280 整張偵測（模擬正式的 1280 外框），new = 1920 整張 + 3×3 切塊；
比較：old 原樣 / 全部換成 new / 寬鬆修正 / 嚴格修正 / 只修黏連 / 只補漏抓 … 的 solar_panel TIoU。
用法：python eo_fix_val.py
"""
import json, os
import cv2
import numpy as np
from ultralytics import YOLO
import official_metric as M
import eo_fix as F
from infer import image_list, to_polygon_v2
from panel_tile_eval import predict, tile_extra

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    cache = os.path.join(HERE, "eo_fix_val_cache.json")
    items = image_list("val", "EO", "0")
    ids = [i for i, _ in items]
    gt0 = M.load_train_gt(ids, ("EO",))
    gt = {k: [{"label": "solar_panel", "points": o["points"]} for o in v if o["label"] == "solar_panel"] for k, v in gt0.items()}
    cracks = {k: [o["points"] for o in v if o["label"] == "crack"] for k, v in gt0.items()}
    if os.path.exists(cache):
        C = json.load(open(cache))
    else:
        model = YOLO(os.path.join(HERE, "runs", "EO_f0_strong", "weights", "best.pt"))
        C = {"old": {}, "new": {}}
        for i, path in items:
            key = "train/EO/image/%s.jpg" % i
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            C["old"][key] = [p for p in (to_polygon_v2(xy, "EO") for xy in predict(model, img, 1280, 0.65)) if p]
            base = [p for p in (to_polygon_v2(xy, "EO") for xy in predict(model, img, 1920, 0.65)) if p]
            C["new"][key] = base + tile_extra(model, img, 1280, 0.65, 3, base, "EO")
        json.dump(C, open(cache, "w"))

    def tiou(P):
        pred = {k: [{"label": "solar_panel", "points": p} for p in v] for k, v in P.items()}
        return M.f1_tiou(pred, gt, keys=list(gt))[1]["solar_panel"]

    print("old（1280）       %.4f" % tiou(C["old"]))
    print("全部換 new        %.4f" % tiou(C["new"]))
    for strict in (False, True):
        F.STRICT = strict
        for only in (("merge", "split", "add"), ("merge",), ("split",), ("add",), ("merge", "add")):
            P, tot = {}, {"merge": 0, "split": 0, "add": 0}
            for k in C["old"]:
                P[k], c = F.fix_image(C["old"][k], C["new"][k], only, cracks.get(k, []))
                for x in tot:
                    tot[x] += c[x]
            print("%s %-22s %.4f  %s" % ("嚴格" if strict else "寬鬆", "+".join(only), tiou(P), tot), flush=True)


if __name__ == "__main__":
    main()
