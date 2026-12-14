# -*- coding: utf-8 -*-
"""溫度統計特徵 + 梯度提升樹的 hotspot 判斷者（參考 Information 2025, 16(7), 608：無人機熱斑偵測上，
特徵式機器學習比 ImageNet 預訓練 CNN 好，CNN 轉移到熱影像效果差）。
輸入沿用 hotspot_cls.make_input 的面板切圖（ch0 = 相對同圖面板的 z 分數 /3、ch2 = 原始亮度），算約 40 個特徵：
z 分位數、熱區（z 高於面板中位數 1/2/3）面積比、最大熱區連通塊、熱點位置、長短軸三等分溫差（diode / substring 型）、
梯度、同圖排名。驗證：灰階三場景（fold 0 / 1 / 2，訓練時排除該 fold）；最後用全部灰階訓練，替彩色測試面板評分。
用法：python feat_cls.py val            三場景驗證（AUC / F1，和 CNN 比）
      python feat_cls.py test [field=hot_feat]   全資料訓練 → side_<field>.json（再 merge_side.py）
"""
import json, os, sys
import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))


def panel_features(x):
    z = x[0] * 3.0                  # 還原 z 分數（make_input 存 z/3，截在 ±3 → ±9）
    raw = x[2] * 255.0
    zf = z.ravel()
    q = np.percentile(zf, [1, 5, 25, 50, 75, 95, 99])
    med = q[3]
    f = list(q) + [zf.mean(), zf.std(), zf.max(), zf.min(), q[6] - q[3], zf.max() - q[3], q[5] - q[3], q[3] - q[1]]
    for t in (1.0, 2.0, 3.0):
        f.append((zf > med + t).mean())
    hot = (z > med + 1.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hot, 8)
    if n > 1:
        big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        a = st[big, cv2.CC_STAT_AREA] / hot.size
        w, h = st[big, cv2.CC_STAT_WIDTH], st[big, cv2.CC_STAT_HEIGHT]
        f += [a, n - 1, w / z.shape[1], h / z.shape[0], a / max(w * h / hot.size, 1e-6)]
    else:
        f += [0, 0, 0, 0, 0]
    yy, xx = np.unravel_index(np.argsort(zf)[-max(3, zf.size // 100):], z.shape)
    cy, cx = yy.mean() / z.shape[0], xx.mean() / z.shape[1]
    f += [cy, cx, min(cy, 1 - cy, cx, 1 - cx)]
    rows = np.array_split(z, 3, axis=0); cols = np.array_split(z, 3, axis=1)
    rm = [r.mean() for r in rows]; cm = [c.mean() for c in cols]
    f += [max(rm) - min(rm), max(cm) - min(cm), max(rm) - np.median(rm), max(cm) - np.median(cm)]
    rprof, cprof = z.mean(1), z.mean(0)
    f += [rprof.max() - np.median(rprof), cprof.max() - np.median(cprof)]
    gy, gx = np.gradient(z)
    f += [np.abs(gx).mean() + np.abs(gy).mean(), raw.mean(), np.percentile(raw, 99)]
    return f


def feats(X, groups):
    F = np.array([panel_features(x) for x in X], np.float32)
    # 同張圖內的排名（中位數、p99、最大值−中位數）：hotspot 是「比同圖其他面板熱」
    extra = np.zeros((len(F), 3), np.float32)
    for g in np.unique(groups):
        m = np.where(groups == g)[0]
        for c, col in enumerate((3, 6, 12)):
            v = F[m, col]
            extra[m, c] = (np.argsort(np.argsort(v)) / max(len(v) - 1, 1)) if len(v) > 1 else 0.5
    return np.concatenate([F, extra], 1)


def model():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                                          l2_regularization=1.0, class_weight={0: 1, 1: 10}, random_state=0)


def run_val():
    import gray_val as G
    X, y, ids = H.load_dataset()
    F = feats(X, ids)
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    print("灰階面板 %d（hotspot %d）、特徵 %d 個" % (len(y), y.sum(), F.shape[1]))
    for k in G.FOLDS:
        va = np.isin(ids, folds[k])
        m = model().fit(F[~va], y[~va])
        p = m.predict_proba(F[va])[:, 1]
        yk, img = y[va], ids[va]
        print("fold %s  AUC %.4f  F1 %.3f  F1(每圖≤1) %.3f  （訓練 %d / 驗證 %d）" % (
            k, H.auc(yk, p), G.best_f1(yk, p)[0], G.best_f1(yk, G.capped(p, img, 1))[0], (~va).sum(), va.sum()), flush=True)


def run_test(field):
    from color_cls import color_crops
    X, y, ids = H.load_dataset()
    m = model().fit(feats(X, ids), y)
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    items = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    crops = color_crops(d, items)
    Xc = np.stack([crops[t] for t in items])
    p = m.predict_proba(feats(Xc, np.array([k for k, _ in items])))[:, 1]
    json.dump({"field": field, "values": [[k, j, round(float(s), 5)] for (k, j), s in zip(items, p)]},
              open(os.path.join(HERE, "side_%s.json" % field), "w", encoding="utf-8"))
    print("彩色面板 %d 片評分完成 → side_%s.json；>0.5 的 %d 片" % (len(items), field, (p > 0.5).sum()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        run_val()
    else:
        run_test(o.get("field", "hot_feat"))
