# -*- coding: utf-8 -*-
"""彩色專用 hotspot 分類器：用 VLM 當老師，替沒有標註的彩色 IR 測試面板做 pseudo-label。

  正樣本：VLM 分數 >= POS 的彩色面板（VLM 很確定是 hotspot）
  負樣本：VLM 分數 <  NEG 的彩色面板（VLM 很確定不是），最多取正樣本的 NEG_RATIO 倍
  不確定的面板不拿來訓練。
訓練資料 = 原本的灰階訓練面板（真標註）+ 上面的彩色 pseudo-label，模型架構與 hotspot_cls.py 相同。
訓練完替所有彩色測試面板加上 hot_c 欄位。

注意：pseudo-label 來自 VLM，VLM 在真實彩色圖上判斷錯的地方，這個分類器也會學錯。
用法：python color_cls.py [src=preds_test_v2_2stage_vlm.json]
輸出：runs/hotspot_cls_color.pt、<src>_c.json
"""
import json, os, sys
import numpy as np
import torch
from hotspot_cls import load_dataset, fit, predict, make_input, image_stats, read_gray

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
POS, NEG, NEG_RATIO = 0.9, 0.05, 15


def test_path(key):
    return os.path.join(ROOT, "9_30_test_set", *key.split("/"))


def color_crops(d, wanted):
    """wanted: {(key, j)}，回傳和 wanted 排序一致的切圖。正規化方式和 reclassify_hotspot.py 相同。"""
    by_key = {}
    for k, j in wanted:
        by_key.setdefault(k, []).append(j)
    out = {}
    for k, js in by_key.items():
        gray = read_gray(test_path(k))
        med, std = image_stats(gray, [o["points"] for o in d[k]])
        for j in js:
            out[(k, j)] = make_input(gray, d[k][j]["points"], med, std)
    return out


def main(src):
    d = json.load(open(os.path.join(HERE, src), encoding="utf-8"))
    items = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    vlm = np.array([d[k][j]["vlm"] for k, j in items])
    pos = [items[i] for i in np.where(vlm >= POS)[0]]
    neg_all = [items[i] for i in np.where(vlm < NEG)[0]]
    rng = np.random.RandomState(0)
    neg = [neg_all[i] for i in rng.choice(len(neg_all), min(len(neg_all), NEG_RATIO * len(pos)), replace=False)]
    print("彩色 pseudo-label：正 %d、負 %d（共 %d 片彩色面板，不確定的 %d 片不用）"
          % (len(pos), len(neg), len(items), len(items) - (vlm >= POS).sum() - (vlm < NEG).sum()), flush=True)
    crops = color_crops(d, pos + neg)
    Xc = np.stack([crops[t] for t in pos + neg])
    yc = np.array([1] * len(pos) + [0] * len(neg))
    X, y, _ = load_dataset()
    Xa, ya = np.concatenate([X, Xc]), np.concatenate([y, yc])
    print("訓練：灰階 %d（hotspot %d）+ 彩色 %d（hotspot %d）" % (len(y), y.sum(), len(yc), yc.sum()), flush=True)
    model = fit(Xa, ya, np.ones(len(ya), bool))
    torch.save(model.state_dict(), os.path.join(HERE, "runs", "hotspot_cls_color.pt"))
    allc = color_crops(d, items)
    p = predict(model, np.stack([allc[t] for t in items]))
    for (k, j), v in zip(items, p):
        d[k][j]["hot_c"] = round(float(v), 4)
    out = src.replace(".json", "_c.json")
    json.dump(d, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    # 和 VLM / 原分類器的一致程度（前 821 名重疊數）
    top = lambda a: set(np.argsort(-np.asarray(a))[:821])
    hot = [d[k][j]["hot"] for k, j in items]
    print("前 821 名重疊：彩色分類器∩VLM %d、彩色分類器∩原分類器 %d"
          % (len(top(p) & top(vlm)), len(top(p) & top(hot))))
    print("wrote", out)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    main(opts.get("src", "preds_test_v2_2stage_vlm.json"))
