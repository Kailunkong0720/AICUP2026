# -*- coding: utf-8 -*-
"""熱點偵測器第二版資料集 = 第一版（yolo_hot：Roboflow RIO + drone）+ ThermoSolar-PV（Kaggle pkdarabi/solarpanel）。

ThermoSolar-PV 是灰階 → 用測試集調色盤（ir_color.colorize，色階隨機 = 增強）轉成偽彩色，和第一版、彩色測試圖一致。
類別：SingleHotSpot / MultiHotSpot → 0 hot；Diode、ByPassed、String → 1 other。
去重：和第一版檔名相同、或 16×16 aHash 距離 ≤ 25（256 位元）的原圖整組不用（約 240 張）。
驗證集維持第一版的 677 張（依來源組保留）；ThermoSolar 全部進訓練（含 Roboflow 的 3 個增強版本）。
用法：python ext_yolo_prep2.py [out=D:\\太陽面板extradata\\yolo_hot2]
"""
import os, sys, shutil, collections
import cv2
import numpy as np
import yaml
from ir_color import colorize

EXT = __import__("ext_path").dev(r"D:\太陽面板extradata")
V1 = os.path.join(EXT, "yolo_hot")
TS = os.path.join(EXT, "thermosolar", "archive", "ImageSet")
HOT_TS = {"SingleHotSpot", "MultiHotSpot"}


def read(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, np.uint8), flag)


def ahash(img_gray):
    s = cv2.resize(img_gray, (16, 16), interpolation=cv2.INTER_AREA)
    return (s > s.mean()).flatten()


def main(out):
    if os.path.exists(out):
        shutil.rmtree(out)
    n = collections.Counter()
    # 1) 第一版：用硬連結（同一顆 D 槽，不佔空間）
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            src, dst = os.path.join(V1, split, sub), os.path.join(out, split, sub)
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                os.link(os.path.join(src, f), os.path.join(dst, f))
        n[(split, "v1")] = len(os.listdir(os.path.join(out, split, "images")))
    # 2) 第一版原圖的 aHash（每個原圖一張）
    v1_names, H = set(), []
    for split in ("train", "val"):
        seen = set()
        for f in os.listdir(os.path.join(V1, split, "images")):
            sid = f.split("_", 1)[1].split(".rf.")[0] if "_" in f else f
            v1_names.add(sid)
            key = f.split(".rf.")[0]
            if key in seen:
                continue
            seen.add(key)
            H.append(ahash(read(os.path.join(V1, split, "images", f), cv2.IMREAD_GRAYSCALE)))
    H = np.array(H)
    names = yaml.safe_load(open(os.path.join(TS, "data.yaml"), encoding="utf-8"))["names"]
    rng = np.random.RandomState(0)
    dup, groups = set(), collections.defaultdict(list)
    for split in ("train", "valid", "test"):
        for f in sorted(os.listdir(os.path.join(TS, split, "images"))):
            groups[f.split(".rf.")[0]].append((split, f))
    for sid, lst in groups.items():
        g = read(os.path.join(TS, lst[0][0], "images", lst[0][1]), cv2.IMREAD_GRAYSCALE)
        if sid in v1_names or (H != ahash(g)).sum(1).min() <= 25:
            dup.add(sid)
    for sid, lst in groups.items():
        if sid in dup:
            continue
        for split, f in lst:
            lf = os.path.join(TS, split, "labels", os.path.splitext(f)[0] + ".txt")
            rows = []
            for r in (open(lf).read().split("\n") if os.path.exists(lf) else []):
                r = r.split()
                if len(r) < 5:
                    continue
                v = list(map(float, r[1:]))
                if len(v) > 4:
                    xs, ys = v[0::2], v[1::2]
                    v = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
                c = 0 if names[int(float(r[0]))] in HOT_TS else 1
                rows.append("%d %.6f %.6f %.6f %.6f" % (c, *v))
                n[("ts", c)] += 1
            img = colorize(read(os.path.join(TS, split, "images", f)), rng=rng)
            base = "ts_" + f
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(out, "train", "images", base))
            open(os.path.join(out, "train", "labels", os.path.splitext(base)[0] + ".txt"), "w").write("\n".join(rows))
            n[("ts", "img")] += 1
    yaml.safe_dump({"path": out, "train": "train/images", "val": "val/images", "names": {0: "hot", 1: "other"}},
                   open(os.path.join(out, "data.yaml"), "w", encoding="utf-8"), allow_unicode=True)
    print("第一版 train %d / val %d 張；ThermoSolar 原圖 %d、重複排除 %d、加入 %d 張（含增強版本），hot 框 %d、other 框 %d"
          % (n[("train", "v1")], n[("val", "v1")], len(groups), len(dup), n[("ts", "img")], n[("ts", 0)], n[("ts", 1)]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("out", os.path.join(EXT, "yolo_hot2")))
