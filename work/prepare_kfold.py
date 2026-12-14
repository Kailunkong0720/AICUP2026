# -*- coding: utf-8 -*-
"""依官方分組（SolarDefectDataset_supplement/train_groups.csv）做 GroupKFold，產生每一折的 YOLO 資料設定。

所有圖片與 YOLO 標註只放一份在 datasets_all/<mod>/{images,labels}，
每一折只寫 train/val 的圖片清單（txt）與 data.yaml，不重複複製圖片。
groups.json / folds.json 會被改寫成官方分組（舊的自行分群結果備份在 groups_mine.json / folds_mine.json）。
"""
import json, os, shutil, glob
from sklearn.model_selection import StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "9_16_train_set", "train")
OUT = os.path.join(HERE, "datasets_all")
CLASSES = {"EO": ["solar_panel", "crack"], "IR": ["solar_panel", "hotspot"]}
N_FOLDS = 5


def write_labels(mod, ids):
    img_dir = os.path.join(OUT, mod, "images")
    lbl_dir = os.path.join(OUT, mod, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    names = CLASSES[mod]
    for i in ids:
        d = json.load(open(os.path.join(SRC, mod, "label", i + ".json"), encoding="utf-8"))
        w, h = d["imageWidth"], d["imageHeight"]
        lines = []
        for s in d["shapes"]:
            if len(s["points"]) < 3:
                continue
            xy = []
            for x, y in s["points"]:
                xy += ["%.6f" % min(max(x / w, 0), 1), "%.6f" % min(max(y / h, 0), 1)]
            lines.append(" ".join([str(names.index(s["label"]))] + xy))
        open(os.path.join(lbl_dir, i + ".txt"), "w").write("\n".join(lines))
        dst = os.path.join(img_dir, i + ".jpg")
        if not os.path.exists(dst):
            shutil.copy(os.path.join(SRC, mod, "image", i + ".jpg"), dst)


def has_anomaly(i):
    for mod in ("EO", "IR"):
        d = json.load(open(os.path.join(SRC, mod, "label", i + ".json"), encoding="utf-8"))
        if any(s["label"] != "solar_panel" for s in d["shapes"]):
            return 1
    return 0


OFFICIAL_GROUPS = os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv")
# 官方 12 組裡異常集中在 G04 / G02 / G01，自動切分很不平均，所以手動指定 4 折：
#   0：G02（遠拍密集面板、隱裂型 hotspot）  1：G04（近拍、破裂型 crack + hotspot）
#   2：G01 + G03（表面缺損 crack、二極體型 hotspot）  3：幾乎正常的場景
OFFICIAL_FOLDS = [["G02", "G10", "G06"], ["G04"], ["G01", "G03", "G09", "G08"], ["G07", "G11", "G12", "G05"]]


def load_official_groups():
    import csv
    return {r["frame_id"]: r["group"] for r in csv.DictReader(open(OFFICIAL_GROUPS, encoding="utf-8-sig"))}


def main():
    groups = load_official_groups()
    json.dump(groups, open(os.path.join(HERE, "groups.json"), "w"), indent=0)
    ids = sorted(groups)
    for mod in ("EO", "IR"):
        write_labels(mod, ids)
    y = [has_anomaly(i) for i in ids]
    g = [groups[i] for i in ids]
    folds = {}
    splits = []
    for k, fold_groups in enumerate(OFFICIAL_FOLDS):
        va = [j for j, i in enumerate(ids) if groups[i] in fold_groups]
        tr = [j for j, i in enumerate(ids) if groups[i] not in fold_groups]
        splits.append((tr, va))
    for k, (tr, va) in enumerate(splits):
        folds[k] = [ids[j] for j in va]
        for mod in ("EO", "IR"):
            base = os.path.join(OUT, mod)
            # 用相對路徑（./ 開頭會相對於清單檔所在資料夾），避免中文路徑的編碼問題
            img = lambda j: "./images/%s.jpg" % ids[j]
            open(os.path.join(base, "fold%d_train.txt" % k), "w", encoding="utf-8").write("\n".join(img(j) for j in tr))
            open(os.path.join(base, "fold%d_val.txt" % k), "w", encoding="utf-8").write("\n".join(img(j) for j in va))
            with open(os.path.join(base, "fold%d.yaml" % k), "w", encoding="utf-8") as f:
                f.write("path: %s\ntrain: fold%d_train.txt\nval: fold%d_val.txt\nnames:\n"
                        % (base.replace("\\", "/"), k, k))
                for c, n in enumerate(CLASSES[mod]):
                    f.write("  %d: %s\n" % (c, n))
        n_an = sum(y[j] for j in va)
        print("fold %d: val %d 張（%d 組），含異常 %d 張" % (k, len(va), len({g[j] for j in va}), n_an))
    json.dump(folds, open(os.path.join(HERE, "folds.json"), "w"), indent=0)
    # 全部資料（最終上傳用的模型）：val 只是讓 ultralytics 能跑，借用 fold 0 的清單（會被訓練看過，分數不具參考性）
    for mod in ("EO", "IR"):
        base = os.path.join(OUT, mod)
        open(os.path.join(base, "all_train.txt"), "w", encoding="utf-8").write(
            "\n".join("./images/%s.jpg" % i for i in ids))
        with open(os.path.join(base, "all.yaml"), "w", encoding="utf-8") as f:
            f.write("path: %s\ntrain: all_train.txt\nval: fold0_val.txt\nnames:\n" % base.replace("\\", "/"))
            for c, n in enumerate(CLASSES[mod]):
                f.write("  %d: %s\n" % (c, n))


if __name__ == "__main__":
    main()
