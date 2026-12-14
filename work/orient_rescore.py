# -*- coding: utf-8 -*-
"""方向修正後重新評分灰階面板（10/28）。

問題：hotspot_cls.warp_panel 把 minAreaRect 的長邊轉成垂直。被影像邊緣截掉的面板可見部分常是「寬 > 高」，
切圖就被轉 90°；訓練集 hotspot 只有 3 / 444 是這種情況 → 分類器沒看過轉向的 hotspot，截邊面板分數系統性偏低。
（例：test_683 下排截邊的電池串亮帶面板 gbest8 只有 0.18，但排行榜反推它是已知真；同場地另 6 張圖的同型面板都 < 0.15 沒被選。）
修正：長邊方向改用同一張圖面板長邊的中位方向（strip_feat.axis_of）；只對方向差 > 45° 的面板重新切圖、用同 8 個全資料模型評分。
輸出 side_hot_gbest8o.json：[k, j, 原分數, 修正後分數, 是否轉向]（只含灰階 IR）。不改 preds_test_tta.json。
用法：python orient_rescore.py test       測試灰階
      python orient_rescore.py train      訓練集健全性檢查（留一場景模型 of{k}_，轉向面板原 / 修正分數）
"""
import json, os, sys, glob
import numpy as np
import cv2
import hotspot_cls as H
import strip_feat as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = ["all_sw_lr1aug_s%d" % s for s in range(4)] + ["all_sw_cslr1_s%d" % s for s in range(4)]   # = hot_gbest8
FOLD_TAGS = ["sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1"]                            # = gbest8 驗證版


def is_flipped(p, ax):
    box = cv2.boxPoints(cv2.minAreaRect(np.array(p, np.float32)))
    e = [box[1] - box[0], box[2] - box[1]]
    a = F._ang(e[int(np.argmax([np.linalg.norm(x) for x in e]))])
    return ax is not None and min(abs(a - ax), 180 - abs(a - ax)) > 45


def warp_axis(gray, poly, ax):
    """同 H.warp_panel，但「垂直邊」= 和 ax 方向最接近的邊（不是最長邊）。"""
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(poly, np.float32)))
    c = box.mean(0)
    box = box[np.argsort(np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0]))]
    d = lambda v: min(abs(F._ang(v) - ax), 180 - abs(F._ang(v) - ax))
    if d(box[1] - box[0]) < d(box[2] - box[1]):         # box[0]→box[1] 應該是水平（離面板方向較遠）的邊
        box = np.roll(box, -1, axis=0)
    dst = np.float32([[0, 0], [H.CROP_W - 1, 0], [H.CROP_W - 1, H.CROP_H - 1], [0, H.CROP_H - 1]])
    M = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
    return cv2.warpPerspective(gray, M, (H.CROP_W, H.CROP_H), flags=cv2.INTER_LINEAR)


def make_input_axis(gray, poly, med, std, ax):
    crop = warp_axis(gray, poly, ax).astype(np.float32)
    z = (crop - med) / std
    local = crop - np.median(crop)
    local = local / (np.abs(local).max() + 1e-3)
    return np.stack([np.clip(z / 3, -3, 3), local, crop / 255.0]).astype(np.float32)


def run_test():
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    keys = [k for k, v in d.items() if "/IR/" in k and v and any("hot" in o for o in v) and not any(o.get("color") for o in v)]
    rows, X = [], []
    for k in keys:
        v = [(j, o) for j, o in enumerate(d[k]) if "hot" in o]
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [o["points"] for _, o in v])
        ax = F.axis_of([o["points"] for _, o in v])
        for j, o in v:
            if is_flipped(o["points"], ax):
                rows.append([k, j, o["hot_gbest8"]])
                X.append(make_input_axis(gray, o["points"], med, std, ax))
    X = np.stack(X)
    P = np.mean([H.predict(H.load_classifier(m), X) for m in MODELS], 0)
    out = [[k, j, round(float(a), 5), round(float(b), 5), True] for (k, j, a), b in zip(rows, P)]
    json.dump({"field": "hot_gbest8o", "values": out}, open(os.path.join(HERE, "side_hot_gbest8o.json"), "w", encoding="utf-8"))
    a = np.array([r[2] for r in out]); b = np.array([r[3] for r in out])
    print("灰階轉向面板 %d 片：原分數 ≥ 0.5 有 %d、修正後 %d；修正後 ≥ 0.3 %d；相關 %.3f" % (
        len(out), (a >= 0.5).sum(), (b >= 0.5).sum(), (b >= 0.3).sum(), np.corrcoef(a, b)[0, 1]))
    for r in sorted(out, key=lambda r: -r[3])[:30]:
        print("   %s j%-3d 原 %.3f → 修正 %.3f" % (r[0].split("/")[-1][:-4], r[1], r[2], r[3]))


def run_train():
    import gray_val as GV
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    res = {"hot": [], "panel": []}
    for fk in GV.FOLDS:
        models = [H.load_classifier(GV.model_name(t, fk)) for t in FOLD_TAGS]
        for f in sorted(glob.glob(os.path.join(H.SRC, "label", "*.json"))):
            i = os.path.basename(f)[:-5]
            if i not in folds[fk]:
                continue
            sh = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
            ax = F.axis_of([s["points"] for s in sh])
            fl = [s for s in sh if is_flipped(s["points"], ax)]
            if not fl:
                continue
            gray = H.read_gray(os.path.join(H.SRC, "image", i + ".jpg"))
            med, std = H.image_stats(gray, [s["points"] for s in sh])
            X0 = np.stack([H.make_input(gray, s["points"], med, std) for s in fl])
            X1 = np.stack([make_input_axis(gray, s["points"], med, std, ax) for s in fl])
            p0 = np.mean([H.predict(m, X0) for m in models], 0); p1 = np.mean([H.predict(m, X1) for m in models], 0)
            for s, a, b in zip(fl, p0, p1):
                res["hot" if s["label"] == "hotspot" else "panel"].append((i, a, b))
    for key, L in res.items():
        if L:
            a = np.array([x[1] for x in L]); b = np.array([x[2] for x in L])
            print("訓練集轉向 %-5s %d 片（fold 0/1/2 留一場景模型）：原 ≥ 0.3 %d、修正後 ≥ 0.3 %d；平均 %.3f → %.3f" % (
                key, len(L), (a >= 0.3).sum(), (b >= 0.3).sum(), a.mean(), b.mean()))
            if key == "hot":
                for x in L:
                    print("   ", x[0], round(float(x[1]), 3), "→", round(float(x[2]), 3))


if __name__ == "__main__":
    _t = __import__("torch")
    if _t.cuda.is_available():
        _t.cuda.set_per_process_memory_fraction(0.9)
    run_test() if sys.argv[1] == "test" else run_train()
