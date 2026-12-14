# -*- coding: utf-8 -*-
"""[fork-2] dt 溫度正規化做成分類器的輸入通道（11/27 晚，主線交辦；本機 5070 Ti）。
背景：色階反推相對溫差 dt_peak（work/dt_feats.py）是唯一有效的新 hotspot 訊號（只加不換 80 片 → Public 0.8915609 → 0.8932139）；
  灰階訓練集 dt 單獨 AUC .92–.998。現有分類器的 3 個通道都是「同圖分散度」正規化（z = (crop − 中位) / 標準差），
  沒有 dt 這種「相對整張圖正常面板、用 (G_n − G_0) 縮放」的刻度。
本檔：建 4 通道切圖快取（第 0～2 通道和 hotspot_cls.make_input 完全相同，第 3 通道 = dt）：
  dt = clip((crop − G_n) / max(G_n − G_0, 5), −3, 3)
  G_n = 同圖所有面板（多邊形內）亮度中位數的中位數；G_0 = 同圖非黑像素（原圖 BGR 總和 ≥ 30）的 1 百分位 —— 同 dt_feats.py / dt_gray_val.py。
  灰階 G = hotspot_cls.read_gray（彩色先 normalize_ir 轉灰階，灰階原圖不變）。
三組快取（D:/AICUP_ext/fork2_dt/，float16）：
  gray  ：9_16_train_set/train/IR 灰階標註面板（順序 = hotspot_cls.load_dataset）
  color ：work/color_val/IR（同一批訓練圖用測試調色盤上色的版本；palette-DG 的第二視角，同 Codex load_color_views）
  test  ：9_30_test_set 彩色 IR，面板 = preds_test_selTC_consq_best.json 的彩色面板（同 dt_feats.py 的 sel / by）
用法：python fork2_dtcls.py cache [which=gray,color,test]
"""
import json, os, sys, time
import numpy as np
import cv2
import hotspot_cls as H
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.environ.get("FORK2_DT_OUT", __import__("ext_path").dev("D:/AICUP_ext/fork2_dt"))   # 遠端 CONAN 用環境變數改路徑
SRC = H.SRC
COLOR_DIR = os.path.join(HERE, "color_val", "IR")


def path_of(which):
    return os.path.join(OUT, "crops4_%s.npz" % which)


def read_img(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    G = cv2.cvtColor(normalize_ir(img), cv2.COLOR_BGR2GRAY)
    return G, img.astype(np.int32).sum(2) >= 30


def dt_stats(G, nb, polys):
    med = []
    for p in polys:
        m = np.zeros(G.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(p)).astype(np.int32)], 1)
        v = G[m.astype(bool)]
        med.append(float(np.median(v)) if v.size else np.nan)
    gn = float(np.nanmedian(med)) if np.isfinite(med).any() else float(np.median(G[nb]))
    g0 = float(np.percentile(G[nb], 1)) if nb.any() else 0.0
    return gn, max(gn - g0, 5.0)


def make_input4(G, poly, med, std, gn, den):
    x = H.make_input(G, poly, med, std)                       # 原本 3 通道（逐位元相同）
    crop = H.warp_panel(G, poly).astype(np.float32)
    dt = np.clip((crop - gn) / den, -3, 3)
    return np.concatenate([x, dt[None]]).astype(np.float16)


def build(which):
    H.set_crop(64, 96); H.set_margin(0)
    t0 = time.time(); X, y, ids = [], [], []
    if which in ("gray", "color"):
        import glob
        for f in sorted(glob.glob(os.path.join(SRC, "label", "*.json"))):
            i = os.path.splitext(os.path.basename(f))[0]
            d = json.load(open(f, encoding="utf-8"))
            shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
            src = os.path.join(SRC, "image", i + ".jpg") if which == "gray" else os.path.join(COLOR_DIR, i + ".jpg")
            G, nb = read_img(src)
            polys = [s["points"] for s in shapes]
            med, std = H.image_stats(G, polys); gn, den = dt_stats(G, nb, polys)
            for s in shapes:
                X.append(make_input4(G, s["points"], med, std, gn, den)); y.append(int(s["label"] == "hotspot")); ids.append(i)
        X, y, ids = np.stack(X), np.array(y, np.uint8), np.array(ids)
        Xg, yg, idg = H.load_dataset()
        assert np.array_equal(y, yg.astype(np.uint8)) and np.array_equal(ids.astype(str), idg.astype(str)), "順序和 load_dataset 不同"
        if which == "gray":   # 前 3 通道必須和現有快取相同（只差 float16 捨入）
            print("前 3 通道 vs hotspot_crops.npz 最大差 %.4f" % float(np.abs(X[:, :3].astype(np.float32) - Xg).max()))
        np.savez(path_of(which), X=X, y=y, ids=ids)
    else:
        sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
        dtp = json.load(open(os.path.join(HERE, "dt_dt_peak_scores.json"), encoding="utf-8"))
        keys = []
        for k in sorted(dtp):
            js = sorted(dtp[k], key=int)
            G, nb = read_img(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            polys = [sel[k][int(j)]["points"] for j in js]
            med, std = H.image_stats(G, polys); gn, den = dt_stats(G, nb, polys)
            for j, p in zip(js, polys):
                X.append(make_input4(G, p, med, std, gn, den)); keys.append("%s|%s" % (k, j))
        X = np.stack(X)
        np.savez(path_of(which), X=X, keys=np.array(keys))
    print("%s：%s（%.0f s）→ %s" % (which, X.shape, time.time() - t0, path_of(which)), flush=True)


def load(which):
    d = np.load(path_of(which), allow_pickle=False)
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "cache":
        for w in o.get("which", "gray,color,test").split(","):
            build(w)
