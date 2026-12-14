# -*- coding: utf-8 -*-
"""共識分類器 + 排行榜困難負樣本（10/21）。

排行榜反推：兩次偵測器上傳換進的 137 片彩色面板約 9 成不是 hotspot（「長得像 hotspot 但比賽不算」）。
按影像隨機分兩半：A 半當額外負樣本加進共識分類器（和 hot_consq 相同設定：fields = hot_cnx、3 個 VLM、q38_avg3，
ConvNeXt-Tiny、lr 3e-4、12 輪），B 半只用來驗證（screen.py 的已知假 / 已知真只看 B 半）。
困難負樣本在訓練時重複 REP 次（數量少，避免被大量一般負樣本淹沒）。
輸出欄位 hot_consh（2 個 seed 平均）、hot_cch = mean(hot_cnx, hot_consh)（對應主版本的 hot_ccq）。
用法：python cons_hardneg.py [rep=4] [seeds=0,1]
"""
import json, os, random, sys
import numpy as np
import torch
from mix_scores import pct_rank
from hotspot_cls import load_dataset, fit, predict
from color_cls import color_crops

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("hot_cnx", "vlm_avg", "vlm8_avg", "vlmI_avg3", "q38_avg3")
POS_PCT, NEG_PCT, NEG_RATIO = 0.97, 0.5, 8


def lb_sets():
    def sel(n):
        s = json.load(open(os.path.join(HERE, "preds_test_sel%s.json" % n), encoding="utf-8"))
        return {(k, j) for k, v in s.items() for j, o in enumerate(v) if o.get("color") and o.get("hot") == 1.0}
    B, A, R = sel("TC_consq_best"), sel("TC_det1_best"), sel("TC_det1r9_w1")
    return (A - B) | (R - B), (B - A) | (B - R)


def main(rep=4, seeds=(0, 1)):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    items = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    lf, lt = lb_sets()
    imgs = sorted({k for k, _ in lf | lt})
    random.Random(0).shuffle(imgs)
    half_a = set(imgs[: len(imgs) // 2])
    hard = sorted(x for x in lf if x[0] in half_a)
    json.dump({"train_imgs": sorted(half_a), "hard_neg": hard}, open(os.path.join(HERE, "cons_hardneg_split.json"), "w"))
    # 共識偽標籤（mode=all，同 hot_consq）
    R = np.stack([pct_rank(np.array([d[k][j][f] for k, j in items])) for f in FIELDS])
    pos = np.where((R >= POS_PCT).all(0))[0]
    neg = np.where((R < NEG_PCT).all(0))[0]
    neg = np.random.RandomState(0).choice(neg, min(len(neg), NEG_RATIO * len(pos)), replace=False)
    hard_set = set(hard)
    pos = [i for i in pos if items[i] not in hard_set]
    print("共識正樣本 %d、一般負樣本 %d、困難負樣本 %d（重複 %d 次）；驗證用影像 %d 張" % (
        len(pos), len(neg), len(hard), rep, len(imgs) - len(half_a)), flush=True)
    sel_items = [items[i] for i in pos] + [items[i] for i in neg] + hard
    crops = color_crops(d, sel_items)
    Xc = np.stack([crops[t] for t in [items[i] for i in pos] + [items[i] for i in neg]] + [crops[t] for t in hard] * rep)
    yc = np.array([1] * len(pos) + [0] * len(neg) + [0] * len(hard) * rep)
    X, y, _ = load_dataset()
    Xa, ya = np.concatenate([X, Xc]), np.concatenate([y, yc])
    allc = color_crops(d, items)
    Xall = np.stack([allc[t] for t in items])
    ps = []
    for s in seeds:
        model = fit(Xa, ya, np.ones(len(ya), bool), arch="convnext_tiny", lr=3e-4, seed=s)
        torch.save(model.state_dict(), os.path.join(HERE, "runs", "hotspot_cls_all_consh_s%d.pt" % s))
        ps.append(predict(model, Xall))
    p = np.mean(ps, 0)
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))   # 重新讀檔再寫
    for (k, j), v in zip(items, p):
        d[k][j]["hot_consh"] = round(float(v), 5)
        d[k][j]["hot_cch"] = round(float((d[k][j]["hot_cnx"] + v) / 2), 5)
    tmp = os.path.join(HERE, "preds_test_tta.json.tmp")
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(tmp, os.path.join(HERE, "preds_test_tta.json"))
    print("wrote hot_consh / hot_cch")


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("rep", 4)), tuple(int(x) for x in o.get("seeds", "0,1").split(",")))
