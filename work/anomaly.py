# -*- coding: utf-8 -*-
"""逐張圖異常偵測：hotspot = 和「同一張圖其他面板」明顯不同的那片（不需要任何彩色標註）。

每張圖的面板大多是正常的，所以：
  A. 樣板殘差（resid）：所有面板拉正成同樣大小，逐像素取中位數當「正常面板樣板」，
     每片面板減掉樣板後，看有沒有明顯比樣板熱的區塊（平滑後的最大正殘差）。
     偽彩色圖每片面板都有相同的左紫右黃漸層，減掉樣板就會抵銷，只留下真正的熱點。
     面板方向可能差 180 度，樣板取「原樣」與「旋轉 180 度」兩者中殘差較小的。
  B. 特徵鄰居距離（knn）：用分類器的倒數第二層特徵，算每片面板到同圖其他面板最近 k 片的平均距離。
用法：
  python anomaly.py val [cls=of0_cnx]    G02（fold 0）上用官方評分比較（分類器基準 0.536）
  python anomaly.py test [cls=all_cnx]   彩色測試面板加上 an_resid、an_knn 欄位（寫回 preds_test_tta.json）
"""
import json, os, sys
import cv2
import numpy as np
import torch
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
K = 5


def image_crops(gray, panels):
    med, std = H.image_stats(gray, [o["points"] for o in panels])
    raw = np.stack([H.warp_panel(gray, o["points"]).astype(np.float32) for o in panels])
    z = (raw - med) / std
    X = np.stack([H.make_input(gray, o["points"], med, std) for o in panels])
    return z, X


def resid_scores(z):
    n = len(z)
    if n < 4:
        return np.zeros(n)
    tmpl = np.median(z, 0)
    tmpl_r = tmpl[::-1, ::-1]
    out = []
    for c in z:
        best = None
        for t in (tmpl, tmpl_r):
            r = cv2.GaussianBlur(c - t, (0, 0), 1.5)
            v = float(np.percentile(r, 99.5))
            best = v if best is None else min(best, v)
        out.append(best)
    out = np.array(out)
    # 用同圖的穩健尺度標準化，讓不同圖可以一起排序
    mad = np.median(np.abs(out - np.median(out))) + 1e-3
    return (out - np.median(out)) / mad


@torch.no_grad()
def embed(model, X):
    feats = []
    for b in range(0, len(X), 256):
        xb = torch.from_numpy(X[b:b + 256]).cuda()
        f = model.forward_features(xb) if hasattr(model, "forward_features") else model.features(xb)
        feats.append(torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1).cpu().numpy() if f.dim() == 4
                     else f.flatten(1).cpu().numpy())
    F = np.concatenate(feats)
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)


def knn_scores(F, k=K, mode="knn"):
    """mode=knn：到最近 k 片的平均距離；mode=centroid：到同圖所有面板平均特徵的距離。"""
    n = len(F)
    if n < k + 2:
        return np.zeros(n)
    if mode == "centroid":
        c = np.median(F, 0)
        c = c / (np.linalg.norm(c) + 1e-6)
        s = 1 - F @ c
    else:
        D = 1 - F @ F.T
        np.fill_diagonal(D, np.inf)
        s = np.sort(D, 1)[:, :k].mean(1)
    mad = np.median(np.abs(s - np.median(s))) + 1e-6
    return (s - np.median(s)) / mad


def hot_gate(z):
    """面板內最亮處（99.5 百分位）比同圖其他面板的中位數高多少（穩健標準化）。
    kNN 不分方向：暗的異常（接線盒、陰影）也會被當成 hotspot；用這個把「沒有比較熱」的異常壓低。"""
    m = np.median(z.reshape(len(z), -1), 1)
    h = np.array([np.percentile(c, 99.5) for c in z]) - m
    mad = np.median(np.abs(h - np.median(h))) + 1e-3
    return (h - np.median(h)) / mad


def score_dict(d, keys, path_of, cls_name, suffix=""):
    """suffix：欄位名稱後綴（例如 _cons → an_knn_cons），用不同分類器的特徵時不覆蓋原欄位。
    另外寫 an_knnh<suffix>：kNN 分數只保留「同時比較熱」的部分（kNN × sigmoid(熱度)）。"""
    model = H.load_classifier(cls_name)       # 也會設定切圖大小
    for k in keys:
        panels = d[k]
        if not panels:
            continue
        gray = H.read_gray(path_of(k))
        z, X = image_crops(gray, panels)
        r = resid_scores(z)
        q = knn_scores(embed(model, X))
        gate = 1 / (1 + np.exp(-hot_gate(z))) if len(panels) >= 4 else np.ones(len(panels))
        for o, a, b, gt in zip(panels, r, q, gate):
            o["an_resid" + suffix] = round(float(a), 4)
            o["an_knn" + suffix] = round(float(b), 4)
            o["an_knnh" + suffix] = round(float(b * gt if b > 0 else b), 4)


def run_val(cls_name):
    import official_metric as M
    from eval_cls import panels as fold0_panels
    from reclassify_hotspot import image_path
    from val_mix import select
    from mix_scores import pct_rank
    d = fold0_panels()
    score_dict(d, list(d), image_path, cls_name)
    items = [o for v in d.values() for o in v]
    m = H.load_classifier(cls_name)
    Xall = []
    for k, v in d.items():
        if v:
            gray = H.read_gray(image_path(k))
            Xall.append(image_crops(gray, v)[1])
    p = H.predict(m, np.concatenate(Xall))
    for o, x in zip(items, p):
        o["cls"] = float(x)
    gt = M.load_train_gt(json.load(open(os.path.join(HERE, "folds.json")))["0"], ("IR",))
    rk = {f: pct_rank(np.array([o[f] for o in items])) for f in ("cls", "an_resid", "an_knn", "an_knnh")}
    for name, w in (("cls", {"cls": 1}), ("an_knn", {"an_knn": 1}), ("an_knnh（只算熱的）", {"an_knnh": 1}),
                    ("cls+knn", {"cls": 1, "an_knn": 1}), ("cls+knnh", {"cls": 1, "an_knnh": 1})):
        s = sum(rk[f] * v for f, v in w.items())
        for o, x in zip(items, s):
            o["_s"] = float(x)
        res = [M.f1_tiou(select(d, "_s", n), gt)[1]["hotspot"] for n in (200, 250, 300)]
        print("%-15s N=200 %.4f  N=250 %.4f  N=300 %.4f" % ((name,) + tuple(res)), flush=True)


def run_test(cls_name, suffix=""):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    keys = [k for k, v in d.items() if v and v[0].get("color")]
    score_dict(d, keys, lambda k: os.path.join(ROOT, "9_30_test_set", *k.split("/")), cls_name, suffix)
    json.dump(d, open(os.path.join(HERE, "preds_test_tta.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote an_resid%s / an_knn%s for %d color images" % (suffix, suffix, len(keys)))


if __name__ == "__main__":
    # python anomaly.py test cls=all_cons suffix=_cons   -> an_knn_cons（用共識分類器的特徵）
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        run_val(opts.get("cls", "of0_cnx"))
    else:
        run_test(opts.get("cls", "all_cnx"), opts.get("suffix", ""))
