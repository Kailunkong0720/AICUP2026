# -*- coding: utf-8 -*-
"""外部 Roboflow 熱影像 → YOLO 熱點偵測資料集（框的是熱點本身，不需要面板外框）。

我們的 IR 面板模型在外部影像上找面板很不準（10/20 測試：近拍圖抓不到、空拍圖框大小對不上）→ 不轉成面板標籤，
改訓練「熱點偵測器」，再到比賽影像上用我們準確的面板外框計分（面板內熱點的最高信心值）。
類別：0 = hot（hotspot / hot module / drone 的 '0'、'2'），1 = other（diode、鳥糞、hot string、reversed polarity、shading）
去重：同一張原圖（檔名 .rf. 前段）的 3 個增強版本只放在同一邊；RIO 包含 spii → 用 RIO + drone 中 RIO 沒有的原圖。
切分：依「來源組」（檔名去掉數字後的前 12 字，例如同一段影片的影格）隨機保留約 15% 的組當驗證，避免相鄰影格同時出現在兩邊。
用法：python ext_yolo_prep.py [out=D:\\太陽面板extradata\\yolo_hot] [val=0.15] [seed=0]
"""
import json, os, random, re, shutil, sys, collections
import yaml

ROOT_EXT = __import__("ext_path").dev(r"D:\太陽面板extradata")
DS = [("rio", "Drone Solar Panel Detecton.v1i.yolov11"), ("drone", "drone.v1i.yolov11")]
HOT = {"hotspot", "hot module", "hotmodule", "0", "2"}


def group_of(sid):
    return re.sub(r"\d+", "", sid)[:12]


def main(out, val_frac=0.15, seed=0):
    files = collections.defaultdict(list)          # sid -> [(ds, img, lbl, names)]
    owner = {}
    for tag, folder in DS:
        names = yaml.safe_load(open(os.path.join(ROOT_EXT, folder, "data.yaml"), encoding="utf-8"))["names"]
        for split in ("train", "valid", "test"):
            idir = os.path.join(ROOT_EXT, folder, split, "images")
            if not os.path.isdir(idir):
                continue
            for f in sorted(os.listdir(idir)):
                sid = f.split(".rf.")[0]
                lf = os.path.join(ROOT_EXT, folder, split, "labels", os.path.splitext(f)[0] + ".txt")
                if not os.path.exists(lf):
                    continue
                if owner.setdefault(sid, tag) != tag:      # 這張原圖已經由前一個資料集（RIO）提供
                    continue
                files[sid].append((tag, os.path.join(idir, f), lf, names))
    groups = sorted({group_of(s) for s in files})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_src = collections.Counter(group_of(s) for s in files)
    val_g, cnt = set(), 0
    for g in groups:                                # 隨機加組，直到驗證集約占 val_frac 的原圖（單一大組不超過 1.5 倍）
        if cnt >= val_frac * len(files):
            break
        if cnt + n_src[g] <= 1.5 * val_frac * len(files):
            val_g.add(g); cnt += n_src[g]
    if os.path.exists(out):
        shutil.rmtree(out)
    stats = collections.Counter()
    for sid, lst in files.items():
        split = "val" if group_of(sid) in val_g else "train"
        if split == "val":
            lst = lst[:1]                            # 驗證集每張原圖只放一個版本
        for tag, img, lf, names in lst:
            rows = []
            for r in open(lf).read().split("\n"):
                r = r.split()
                if len(r) < 5:
                    continue
                v = list(map(float, r[1:]))
                if len(v) > 4:                       # 多邊形 → 外接框
                    xs, ys = v[0::2], v[1::2]
                    v = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
                c = 0 if names[int(r[0])] in HOT else 1
                rows.append("%d %.6f %.6f %.6f %.6f" % (c, *v))
                stats[(split, c)] += 1
            base = "%s_%s" % (tag, os.path.basename(img))
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(out, split, sub), exist_ok=True)
            shutil.copyfile(img, os.path.join(out, split, "images", base))
            open(os.path.join(out, split, "labels", os.path.splitext(base)[0] + ".txt"), "w").write("\n".join(rows))
            stats[(split, "img")] += 1
    yaml.safe_dump({"path": out, "train": "train/images", "val": "val/images", "names": {0: "hot", 1: "other"}},
                   open(os.path.join(out, "data.yaml"), "w", encoding="utf-8"), allow_unicode=True)
    json.dump({"val_groups": sorted(val_g), "train_groups": sorted(set(groups) - val_g)},
              open(os.path.join(out, "split.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("原圖 %d、組 %d（驗證組 %d：%s）" % (len(files), len(groups), len(val_g), sorted(val_g)))
    for s in ("train", "val"):
        print("  %-5s 影像 %5d  hot 框 %5d  other 框 %5d" % (s, stats[(s, "img")], stats[(s, 0)], stats[(s, 1)]))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    main(opts.get("out", os.path.join(ROOT_EXT, "yolo_hot")), float(opts.get("val", 0.15)), int(opts.get("seed", 0)))
