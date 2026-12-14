# -*- coding: utf-8 -*-
"""影像增強 / 簡易超解析度小實驗（10/24，使用者要求：讓模型看得更清楚）。

先增強「整張原始灰階影像」，再切面板（64×96 三通道，同 hotspot_cls.make_input），訓練與驗證用同一種增強。
  base     不增強（對照組，同程式重訓）
  unsharp  g + 0.8 × (g − GaussianBlur σ1)
  clahe    CLAHE（clip 2.0、8×8）
  nlm      fastNlMeansDenoising（h=5）後再輕度銳化 0.5
  lanczos  整張圖 Lanczos ×2 放大後再切（外框座標 ×2）= 不需下載模型的簡易超解析度
每個變體：ConvNeXt-Tiny-22k、lr 1e-4、增強 blur+shift、seed 0、12 輪，3 個場景各訓練一次（排除該場景），
驗證指標：AP、最佳 F1、前 R 片對中（R = 真 hotspot 數），各場景分開看（近拍 fold 1 最重要）。
用法：python enh_exp.py [variants=base,unsharp,clahe,nlm,lanczos]   → enh_exp.json
"""
import os
os.environ["HOTSPOT_AUG"] = "blur,shift"
import json, glob, sys, time
import cv2
import numpy as np
import hotspot_cls as H
import gray_val as GV

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"


def enhance(g, kind):
    if kind == "base":
        return g, 1.0
    if kind == "unsharp":
        f = g.astype(np.float32)
        return np.clip(f + 0.8 * (f - cv2.GaussianBlur(f, (0, 0), 1.0)), 0, 255).astype(np.uint8), 1.0
    if kind == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g), 1.0
    if kind == "nlm":
        f = cv2.fastNlMeansDenoising(g, None, h=5, templateWindowSize=7, searchWindowSize=21).astype(np.float32)
        return np.clip(f + 0.5 * (f - cv2.GaussianBlur(f, (0, 0), 1.0)), 0, 255).astype(np.uint8), 1.0
    if kind == "lanczos":
        return cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4), 2.0
    raise ValueError(kind)


def build(kind):
    cache = os.path.join(HERE, "enh_crops_%s.npz" % kind)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["y"], z["ids"]
    H.set_crop(64, 96); H.set_margin(0)
    X, y, ids = [], [], []
    for f in sorted(glob.glob(os.path.join(H.SRC, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        d = json.load(open(f, encoding="utf-8"))
        g, sc = enhance(H.read_gray(os.path.join(H.SRC, "image", i + ".jpg")), kind)
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        pts = [(np.asarray(s["points"], np.float32) * sc).tolist() for s in shapes]
        med, std = H.image_stats(g, pts)
        for s, p in zip(shapes, pts):
            X.append(H.make_input(g, p, med, std)); y.append(1 if s["label"] == "hotspot" else 0); ids.append(i)
    X, y, ids = np.stack(X), np.array(y), np.array(ids)
    np.savez_compressed(cache, X=X, y=y, ids=ids)
    return X, y, ids


def metrics(yk, s):
    o = np.argsort(-s, kind="stable"); R = int(yk.sum())
    prec = np.cumsum(yk[o]) / np.arange(1, len(o) + 1)
    return {"ap": float((prec * yk[o]).sum() / R), "f1": GV.best_f1(yk, s)[0], "hit": int(yk[o][:R].sum()), "R": R}


def key_of(kind, k, seed):
    return "%s_f%s" % (kind, k) if seed == 0 else "%s_f%s_s%d" % (kind, k, seed)


def main(variants, seeds=(0,)):
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    out_path = os.path.join(HERE, "enh_exp.json")
    for kind in variants:
        t0 = time.time()
        X, y, ids = build(kind)
        for seed in seeds:
            for k in GV.FOLDS:
                res = json.load(open(out_path)) if os.path.exists(out_path) else {}
                key = key_of(kind, k, seed)
                if key in res:
                    continue
                te = np.isin(ids, folds[k])
                model = H.fit(X, y, ~te, None, EPOCHS=12, arch=ARCH, seed=seed, lr=1e-4)
                res[key] = metrics(y[te], H.predict(model, X[te]))
                del model
                import torch; torch.cuda.empty_cache()
                json.dump(res, open(out_path, "w"), indent=1)
                print("%-8s seed %d fold %s  AP %.3f  F1 %.3f  前 R 片 %d/%d" % (kind, seed, k, res[key]["ap"], res[key]["f1"], res[key]["hit"], res[key]["R"]), flush=True)
        print("== %s 完成（%.0f 分鐘）" % (kind, (time.time() - t0) / 60), flush=True)
    summary(variants)


def summary(variants, seeds=(0, 1, 2)):
    res = json.load(open(os.path.join(HERE, "enh_exp.json")))
    print("\n%-8s %5s %26s %26s %26s %10s" % ("變體", "seeds", "遠拍 AP / 對中", "近拍 AP / 對中", "其他 AP / 對中", "對中合計"))
    for kind in variants:
        got = [s for s in seeds if all(key_of(kind, k, s) in res for k in GV.FOLDS)]
        if not got:
            continue
        cells, tot = [], []
        for k in GV.FOLDS:
            ap = [res[key_of(kind, k, s)]["ap"] for s in got]; hit = [res[key_of(kind, k, s)]["hit"] for s in got]
            cells.append("%.3f±%.3f / %5.1f±%4.1f" % (np.mean(ap), np.std(ap), np.mean(hit), np.std(hit)))
        tot = [sum(res[key_of(kind, k, s)]["hit"] for k in GV.FOLDS) for s in got]
        print("%-8s %5d %s %6.1f±%4.1f" % (kind, len(got), " ".join(cells), np.mean(tot), np.std(tot)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    v = o.get("variants", "base,unsharp,clahe,nlm,lanczos").split(",")
    if o.get("summary"):
        summary(v)
    else:
        main(v, tuple(int(s) for s in o.get("seeds", "0").split(",")))
