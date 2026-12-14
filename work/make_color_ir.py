# -*- coding: utf-8 -*-
"""把訓練集灰階 IR 做成假彩色版本，加進 YOLO 資料集，並建立彩色驗證集。

產生：
  datasets_all/IR/images/<id>_c.jpg、labels/<id>_c.txt   假彩色圖（標註和原圖相同）
  datasets_all/IR/foldK_c.yaml   訓練 = 灰階 + 假彩色（train 部分），驗證 = 灰階 val
  color_val/IR/<id>.jpg          第 K 折 val 的假彩色版（給 infer.py src=color 評估用）
"""
import json, os, shutil
import cv2
import numpy as np
from ir_color import colorize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(HERE, "datasets_all", "IR")
N_FOLDS = 5


def main():
    groups = json.load(open(os.path.join(HERE, "groups.json")))
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    rng = np.random.RandomState(0)
    color_dir = os.path.join(HERE, "color_val", "IR")
    os.makedirs(color_dir, exist_ok=True)
    for i in sorted(groups):
        src = os.path.join(BASE, "images", i + ".jpg")
        im = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
        c = colorize(im, rng)
        ok, buf = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 90])
        buf.tofile(os.path.join(BASE, "images", i + "_c.jpg"))
        buf.tofile(os.path.join(color_dir, i + ".jpg"))
        shutil.copy(os.path.join(BASE, "labels", i + ".txt"), os.path.join(BASE, "labels", i + "_c.txt"))
    for k in range(N_FOLDS):
        val = set(folds[str(k)])
        tr = [i for i in sorted(groups) if i not in val]
        lines = ["./images/%s.jpg" % i for i in tr] + ["./images/%s_c.jpg" % i for i in tr]
        open(os.path.join(BASE, "fold%d_train_c.txt" % k), "w", encoding="utf-8").write("\n".join(lines))
        with open(os.path.join(BASE, "fold%d_c.yaml" % k), "w", encoding="utf-8") as f:
            f.write("path: %s\ntrain: fold%d_train_c.txt\nval: fold%d_val.txt\nnames:\n  0: solar_panel\n  1: hotspot\n"
                    % (BASE.replace("\\", "/"), k, k))
    # 全部資料（最終模型用）
    allc = ["./images/%s.jpg" % i for i in sorted(groups)] + ["./images/%s_c.jpg" % i for i in sorted(groups)]
    open(os.path.join(BASE, "all_c.txt"), "w", encoding="utf-8").write("\n".join(allc))
    with open(os.path.join(BASE, "all_c.yaml"), "w", encoding="utf-8") as f:
        f.write("path: %s\ntrain: all_c.txt\nval: fold0_val.txt\nnames:\n  0: solar_panel\n  1: hotspot\n"
                % BASE.replace("\\", "/"))
    print("done: %d 張假彩色" % len(groups))


if __name__ == "__main__":
    main()
