# -*- coding: utf-8 -*-
"""「偽彩色往返」資料增強：灰階訓練圖 → 隨機色階上 ironbow 偽彩色 → 用和測試集完全相同的方式（normalize_ir）轉回灰階。

測試集 3 成 IR 是偽彩色，分類器看的是「彩色轉灰階」後的圖；ironbow 的亮度和溫度不是線性關係，
熱斑的亮度、對比和訓練用的原生灰階不同。往返增強讓模型在訓練時就看過這種失真。
用法：
  python rt_aug.py val      fold 0：原模型 vs 加往返增強的模型，在 G02 原灰階 / G02 往返（模擬彩色）上比較 AUC、AP、最佳 F1
  python rt_aug.py final    全資料訓練 all_cnx_rt，替測試集 IR 面板加上 hot_cnx_rt（寫回 preds_test_tta.json）
"""
import json, os, sys, glob
import cv2
import numpy as np
import torch
import hotspot_cls as H
from ir_color import colorize, normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_rt(seed):
    """和 H.load_dataset() 同順序、同標籤的往返版切圖（每張圖一組隨機色階）。"""
    cache = os.path.join(HERE, "hotspot_crops_rt%d.npz" % seed)
    if os.path.exists(cache):
        return np.load(cache)["X"]
    rng = np.random.RandomState(seed)
    X = []
    for f in sorted(glob.glob(os.path.join(H.SRC, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        d = json.load(open(f, encoding="utf-8"))
        img = cv2.imdecode(np.fromfile(os.path.join(H.SRC, "image", i + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(normalize_ir(colorize(img, rng)), cv2.COLOR_BGR2GRAY)
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        med, std = H.image_stats(gray, [s["points"] for s in shapes])
        for s in shapes:
            X.append(H.make_input(gray, s["points"], med, std))
    X = np.stack(X)
    np.savez_compressed(cache, X=X)
    return X


def ap(y, p):
    o = np.argsort(-p)
    t = y[o]
    prec = np.cumsum(t) / np.arange(1, len(t) + 1)
    return float((prec * t).sum() / max(t.sum(), 1))


def report(name, m, Xv, yv):
    p = H.predict(m, Xv)
    f1 = max(2 * ((p >= t) & (yv == 1)).sum() / max((p >= t).sum() + yv.sum(), 1) for t in np.arange(0.05, 1, 0.05))
    print("  %-24s AUC %.4f  AP %.4f  bestF1 %.3f" % (name, H.auc(yv, p), ap(yv, p), f1), flush=True)


def run_val():
    X, y, ids = H.load_dataset()
    R1, R9 = load_rt(1), load_rt(99)          # 99：驗證用、和訓練用不同的隨機色階
    va_ids = set(json.load(open(os.path.join(HERE, "folds.json")))["0"])
    va = np.array([i in va_ids for i in ids])
    tr = ~va
    base = H.load_classifier("of0_cnx")
    # 訓練：原灰階 + 往返版（各一份），驗證集印原灰階 AUC
    Xa = np.concatenate([X, R1]); ya = np.concatenate([y, y])
    tra = np.concatenate([tr, tr]); vaa = np.concatenate([va, np.zeros_like(va)])
    m = H.fit(Xa, ya, tra, vaa, arch="convnext_tiny")
    torch.save(m.state_dict(), os.path.join(HERE, "runs", "hotspot_cls_of0_cnx_rt.pt"))
    open(os.path.join(HERE, "runs", "hotspot_cls_of0_cnx_rt.arch"), "w").write("convnext_tiny 64 96")
    for tag, Xv in (("G02 原灰階", X[va]), ("G02 往返（模擬彩色）", R9[va])):
        print(tag)
        report("原模型 of0_cnx", base, Xv, y[va])
        report("往返增強 of0_cnx_rt", m, Xv, y[va])


def run_final():
    X, y, ids = H.load_dataset()
    R1 = load_rt(1)
    Xa = np.concatenate([X, R1]); ya = np.concatenate([y, y])
    m = H.fit(Xa, ya, np.ones(len(ya), bool), arch="convnext_tiny")
    torch.save(m.state_dict(), os.path.join(HERE, "runs", "hotspot_cls_all_cnx_rt.pt"))
    open(os.path.join(HERE, "runs", "hotspot_cls_all_cnx_rt.arch"), "w").write("convnext_tiny 64 96")
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    res = {}
    for k, v in d.items():
        v = [o for o in v if "hot" in o]
        if "/IR/" not in k or not v:
            continue
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [o["points"] for o in v])
        res[k] = H.predict(m, np.stack([H.make_input(gray, o["points"], med, std) for o in v]))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))   # 重讀，避免蓋掉別人的欄位
    for k, p in res.items():
        for o, x in zip([o for o in d[k] if "hot" in o], p):
            o["hot_cnx_rt"] = round(float(x), 5)
    json.dump(d, open(os.path.join(HERE, "preds_test_tta.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote hot_cnx_rt")


if __name__ == "__main__":
    run_val() if sys.argv[1] == "val" else run_final()
