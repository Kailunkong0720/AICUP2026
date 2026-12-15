# -*- coding: utf-8 -*-
"""熱點偵測器第三版資料集：第二版的全部影像都「換成測試集的調色盤」。

10/20 試跑：第一版偵測器（外部影像原本的鐵紅調色盤）在彩色測試圖上 89% 面板都觸發，和其他判斷者一致度低
（前 1100 名重疊 361～490）、前 900 名亮點比例只有 41% → 調色盤不同造成領域差異（測試圖整片面板偏黃白）。
做法：外部偽彩色圖 → 亮度（鐵紅調色盤的亮度隨溫度單調增加）→ ir_color.colorize（測試集估出的調色盤，
色階隨機 = 增強）；ThermoSolar 直接用原始灰階重新上色。驗證集同樣轉換（和測試圖同色調才有參考價值）。
用 CPU 多個處理程序平行處理。
用法：python ext_yolo_prep3.py [workers=12] [out=D:\\太陽面板extradata\\yolo_hot3]
"""
import os, sys, shutil
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

EXT = __import__("ext_path").dev(r"D:\太陽面板extradata")
V2 = os.path.join(EXT, "yolo_hot2")
TS = os.path.join(EXT, "thermosolar", "archive", "ImageSet")


def job(args):
    src, dst, seed = args
    from ir_color import colorize
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
    out = colorize(img, rng=np.random.RandomState(seed))
    cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(dst)
    return 1


def main(out, workers):
    if os.path.exists(out):
        shutil.rmtree(out)
    ts_path = {}
    for split in ("train", "valid", "test"):
        d = os.path.join(TS, split, "images")
        for f in os.listdir(d):
            ts_path["ts_" + f] = os.path.join(d, f)
    tasks = []
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(out, split, sub), exist_ok=True)
        for f in os.listdir(os.path.join(V2, split, "labels")):
            os.link(os.path.join(V2, split, "labels", f), os.path.join(out, split, "labels", f))
        for i, f in enumerate(sorted(os.listdir(os.path.join(V2, split, "images")))):
            src = ts_path.get(f, os.path.join(V2, split, "images", f))     # ThermoSolar 用原始灰階
            tasks.append((src, os.path.join(out, split, "images", f), i * 7919 + (split == "val")))
    with ProcessPoolExecutor(workers) as ex:
        n = sum(ex.map(job, tasks, chunksize=64))
    open(os.path.join(out, "data.yaml"), "w", encoding="utf-8").write(
        "path: %s\ntrain: train/images\nval: val/images\nnames:\n  0: hot\n  1: other\n" % out.replace("\\", "/"))
    print("第三版：%d 張重新上色（測試集調色盤）→ %s" % (n, out))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("out", os.path.join(EXT, "yolo_hot3")), int(o.get("workers", 12)))
