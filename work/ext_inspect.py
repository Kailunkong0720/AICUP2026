# -*- coding: utf-8 -*-
"""外部 Roboflow 熱影像資料集（YOLO 格式）的統計與抽樣畫框檢查。
Roboflow 匯出的 train 有「每張原圖 3 個增強版本」，檔名 <原圖>_jpg.rf.<hash>.jpg → 用 .rf. 前面的部分當原圖 id 去重。
用法：python ext_inspect.py [root=D:\\太陽面板extradata] [n=6]
輸出：每個資料集 × split 的原圖數、各類別框數、框的相對大小；畫框的抽樣圖存到 work/ext_vis/
"""
import os, sys, random, collections
import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def src_id(name):
    return name.split(".rf.")[0]


def read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def main(root, n):
    out = os.path.join(HERE, "ext_vis")
    os.makedirs(out, exist_ok=True)
    rng = random.Random(0)
    for ds in sorted(os.listdir(root)):
        dpath = os.path.join(root, ds)
        if not os.path.isdir(dpath):
            continue
        names = yaml.safe_load(open(os.path.join(dpath, "data.yaml"), encoding="utf-8"))["names"]
        print("=====", ds, names)
        for split in ("train", "valid", "test"):
            idir, ldir = os.path.join(dpath, split, "images"), os.path.join(dpath, split, "labels")
            if not os.path.isdir(idir):
                continue
            imgs = sorted(os.listdir(idir))
            srcs = collections.Counter(src_id(f) for f in imgs)
            cls_n, sizes, n_lab, n_empty = collections.Counter(), collections.defaultdict(list), 0, 0
            seen = set()
            for f in imgs:
                lf = os.path.join(ldir, os.path.splitext(f)[0] + ".txt")
                if not os.path.exists(lf):
                    continue
                rows = [r.split() for r in open(lf).read().strip().splitlines() if r.strip()]
                n_lab += 1
                n_empty += not rows
                if src_id(f) in seen:          # 同一張原圖只算一次
                    continue
                seen.add(src_id(f))
                for r in rows:
                    c = int(r[0])
                    vals = list(map(float, r[1:]))
                    if len(vals) == 4:
                        w, h = vals[2], vals[3]
                    else:                       # 多邊形
                        xs, ys = vals[0::2], vals[1::2]
                        w, h = max(xs) - min(xs), max(ys) - min(ys)
                    cls_n[names[c]] += 1
                    sizes[names[c]].append(w * h)
            print("  %-5s 影像 %5d（原圖 %4d）有標註檔 %5d（空的 %d）" % (split, len(imgs), len(srcs), n_lab, n_empty))
            for k, v in cls_n.most_common():
                print("        %-18s 框 %5d   面積中位數 %.4f（占整張圖比例）" % (k, v, float(np.median(sizes[k]))))
            # 抽樣畫框（valid / test 沒有增強，優先用）
            if split in ("valid", "test") or not os.path.isdir(os.path.join(dpath, "valid", "images")):
                pick = [f for f in imgs if os.path.exists(os.path.join(ldir, os.path.splitext(f)[0] + ".txt"))]
                for f in rng.sample(pick, min(n, len(pick))):
                    im = read(os.path.join(idir, f))
                    H, W = im.shape[:2]
                    for r in open(os.path.join(ldir, os.path.splitext(f)[0] + ".txt")).read().strip().splitlines():
                        r = r.split()
                        c, vals = int(r[0]), list(map(float, r[1:]))
                        if len(vals) == 4:
                            x, y, w, h = vals
                            p1, p2 = (int((x - w / 2) * W), int((y - h / 2) * H)), (int((x + w / 2) * W), int((y + h / 2) * H))
                        else:
                            xs, ys = vals[0::2], vals[1::2]
                            p1, p2 = (int(min(xs) * W), int(min(ys) * H)), (int(max(xs) * W), int(max(ys) * H))
                        cv2.rectangle(im, p1, p2, (0, 255, 0), 1)
                        cv2.putText(im, names[c], (p1[0], max(10, p1[1] - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
                    tag = ds.split(".")[0].replace(" ", "_")[:12]
                    cv2.imencode(".jpg", im)[1].tofile(os.path.join(out, "%s_%s_%s.jpg" % (tag, split, src_id(f)[:20])))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    main(opts.get("root", __import__("ext_path").dev(r"D:\太陽面板extradata")), int(opts.get("n", 6)))
