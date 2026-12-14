# -*- coding: utf-8 -*-
"""整張圖彩色自動調幅模擬（10/29，彩色新框架）：訓練集灰階 IR → 像測試彩色圖的偽彩色畫面。

真實彩色測試圖（200 張）：面板像素反查調色盤（palette.npy 最近色）後，位置分布約 1% 52、中位數 176、95% 246、99.9% 255
→ 熱像儀自動調幅讓面板佔滿大半條調色盤、最熱處一定是白色。舊 ir_color.colorize 是線性隨機範圍，形狀不同。
模擬：每張訓練圖的面板像素亮度排序（CDF）→ 對應到「隨機一張真實彩色圖」的調色盤分布曲線（分位數對應，保持冷熱順序）
→ 套調色盤 → 背景維持黑色 → JPEG（品質 85～95）。
用法：python sim_color.py curves        從真實彩色測試圖算 200 條分布曲線 → color_curves.npy
      python sim_color.py build [r=2]    產生 datasets_color/IR（每張訓練圖 r 個版本，標註沿用 datasets_all/IR/labels）
      python sim_color.py preview        tools/sim_color_preview.jpg（真實彩色 vs 模擬）
"""
import json, os, sys, glob, random, shutil
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAL = np.load(os.path.join(HERE, "palette.npy")).reshape(-1, 3).astype(np.uint8)
Q = np.linspace(0, 100, 101)
OUT = os.path.join(HERE, "datasets_color", "IR")


def read(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def curves():
    from scipy.spatial import cKDTree
    T = cKDTree(PAL.astype(np.float32))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    keys = sorted(k for k, v in d.items() if "/IR/" in k and any(o.get("color") for o in v))
    C = []
    for k in keys:
        img = read(os.path.join(ROOT, "9_30_test_set", *k.split("/"))).astype(np.float32)
        m = np.zeros(img.shape[:2], np.uint8)
        for o in d[k]:
            if o.get("color"):
                cv2.fillPoly(m, [np.array(o["points"], np.int32)], 1)
        _, idx = T.query(img[m > 0][::3])
        C.append(np.percentile(idx, Q))
    C = np.array(C)
    np.save(os.path.join(HERE, "color_curves.npy"), C)
    print("color_curves.npy：%d 條；中位數曲線 1/50/99%% = %s" % (len(C), np.median(C, 0)[[1, 50, 99]].round(0)))


def simulate(gray, polys, curve, rng):
    """gray：訓練 IR 灰階（2D）；polys：面板多邊形；curve：101 點目標分位數（調色盤位置）。"""
    m = np.zeros(gray.shape, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.asarray(p, np.int32)], 1)
    src = gray[m > 0] if (m > 0).sum() > 200 else gray[gray > 10]
    sq = np.percentile(src.astype(np.float32), Q)
    sq = np.maximum.accumulate(sq + np.arange(101) * 1e-4)              # 嚴格遞增，避免平台
    idx = np.interp(gray.astype(np.float32), sq, curve, left=curve[0], right=curve[-1])
    out = PAL[np.clip(np.round(idx), 0, 255).astype(np.uint8)].copy()       # palette.npy 已是 BGR（第 128 格 = 橘紅）
    out[gray <= 10] = 0
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(85, 96))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def train_items():
    src = os.path.join(ROOT, "9_16_train_set", "train", "IR")
    for f in sorted(glob.glob(os.path.join(src, "label", "*.json"))):
        i = os.path.basename(f)[:-5]
        sh = [s["points"] for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        yield i, os.path.join(src, "image", i + ".jpg"), sh


def build(r):
    C = np.load(os.path.join(HERE, "color_curves.npy"))
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True); os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)
    lab_src = os.path.join(HERE, "datasets_all", "IR", "labels")
    n = 0
    for i, path, sh in train_items():
        g = cv2.cvtColor(read(path), cv2.COLOR_BGR2GRAY)
        for s in range(r):
            img = simulate(g, sh, C[rng.integers(len(C))], rng)
            name = "%s_s%d" % (i, s)
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 98])[1].tofile(os.path.join(OUT, "images", name + ".jpg"))
            shutil.copyfile(os.path.join(lab_src, i + ".txt"), os.path.join(OUT, "labels", name + ".txt"))
            n += 1
    # 切分：沿用 datasets_all/IR 的 fold0（val）/ 其餘（train），只觀察過擬合；另存全資料清單
    val_ids = {os.path.basename(l.strip())[:-4] for l in open(os.path.join(HERE, "datasets_all", "IR", "fold0_val.txt"))}
    imgs = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(OUT, "images", "*.jpg")))
    tr = ["./images/%s.jpg" % x for x in imgs if x.rsplit("_s", 1)[0] not in val_ids]
    va = ["./images/%s.jpg" % x for x in imgs if x.rsplit("_s", 1)[0] in val_ids]
    open(os.path.join(OUT, "train.txt"), "w").write("\n".join(tr) + "\n")
    open(os.path.join(OUT, "val.txt"), "w").write("\n".join(va) + "\n")
    open(os.path.join(OUT, "all.txt"), "w").write("\n".join(tr + va) + "\n")
    for name, t in (("data.yaml", "train.txt"), ("all.yaml", "all.txt")):
        open(os.path.join(OUT, name), "w", encoding="utf-8").write(
            "path: %s\ntrain: %s\nval: val.txt\nnames:\n  0: solar_panel\n  1: hotspot\n" % (OUT.replace("\\", "/"), t))
    print("模擬彩色 %d 張（train %d / val %d）→ %s" % (n, len(tr), len(va), OUT))


def preview():
    C = np.load(os.path.join(HERE, "color_curves.npy")); rng = np.random.default_rng(1)
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    real = [k for k, v in d.items() if "/IR/" in k and any(o.get("color") for o in v)][:3]
    tiles = [cv2.resize(read(os.path.join(ROOT, "9_30_test_set", *k.split("/"))), (400, 320)) for k in real]
    items = list(train_items())
    for i, path, sh in (items[100], items[500], items[900]):
        g = cv2.cvtColor(read(path), cv2.COLOR_BGR2GRAY)
        tiles.append(cv2.resize(simulate(g, sh, C[rng.integers(len(C))], rng), (400, 320)))
    cv2.imencode(".jpg", np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))[1].tofile(os.path.join(HERE, "tools", "sim_color_preview.jpg"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    {"curves": curves, "preview": preview}.get(sys.argv[1], lambda: build(int(o.get("r", 2))))()
