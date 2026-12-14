# -*- coding: utf-8 -*-
"""兩階段 hotspot：IR 分割模型只負責找出每一片面板，hotspot / solar_panel 由分類器決定。

用法：python reclassify_hotspot.py preds_test.json [fold=all] [src=gray|color]
  （src=color：驗證時讀假彩色 IR，對應 infer.py src=color）
  讀取 infer.py 的原始預測，對 IR 圖中的每一片面板（不論原本是 solar_panel 或 hotspot，
  且 conf >= PANEL_CONF）跑 hotspot 分類器，把結果寫成 <輸入檔名>_2stage.json，
  每個 IR 物件會多一個 hot 欄位（hotspot 機率），label 依 hot >= 0.5 決定；
  之後 build_submission.py 可用 hotspot 門檻再調。
"""
import json, os, sys
import cv2
import numpy as np
from shapely.geometry import Polygon
from ir_color import is_pseudocolor
from hotspot_cls import read_gray, image_stats, make_input, load_classifier, predict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PANEL_CONF = 0.3   # 分割模型認為「是一片面板」的門檻（不分類別）
NMS_IOU = 0.6      # solar_panel 與 hotspot 兩類可能對同一片面板各出一個框，合併掉


def image_path(key, src="gray"):
    split = key.split("/")[0]
    if split == "train" and src == "color":
        return os.path.join(HERE, "color_val", "IR", key.split("/")[-1])
    base = "9_16_train_set" if split == "train" else "9_30_test_set"
    return os.path.join(ROOT, base, *key.split("/"))


def merge_panels(objs):
    """不分類別做 NMS：同一片面板只留 conf 最高的一個。"""
    objs = sorted(objs, key=lambda o: -o["conf"])
    keep, polys = [], []
    for o in objs:
        p = Polygon(o["points"]).buffer(0)
        if p.area <= 0:
            continue
        if any(p.intersection(q).area / (p.union(q).area + 1e-9) > NMS_IOU for q in polys):
            continue
        keep.append(o)
        polys.append(p)
    return keep


def main(path, fold="all", src="gray"):
    raw = json.load(open(path, encoding="utf-8"))
    model = load_classifier(fold)
    out = {}
    for key, objs in raw.items():
        if "/IR/" not in key:
            out[key] = objs
            continue
        panels = merge_panels([o for o in objs if o["conf"] >= PANEL_CONF])
        if not panels:
            out[key] = []
            continue
        bgr = cv2.imdecode(np.fromfile(image_path(key, src), dtype=np.uint8), cv2.IMREAD_COLOR)
        color = bool(is_pseudocolor(bgr))
        gray = read_gray(image_path(key, src))
        med, std = image_stats(gray, [o["points"] for o in panels])
        X = np.stack([make_input(gray, o["points"], med, std) for o in panels])
        hot = predict(model, X)
        out[key] = [dict(o, hot=round(float(h), 4), color=color,
                         label="hotspot" if h >= 0.5 else "solar_panel")
                    for o, h in zip(panels, hot)]
    dst = path.replace(".json", "_2stage.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False)
    n_hot = sum(o["label"] == "hotspot" for k, v in out.items() if "/IR/" in k for o in v)
    n_img = sum(any(o["label"] == "hotspot" for o in v) for k, v in out.items() if "/IR/" in k)
    print("wrote %s：hotspot %d 個，分布在 %d 張 IR 圖" % (dst, n_hot, n_img))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], opts.get("fold", "all"), opts.get("src", "gray"))
