# -*- coding: utf-8 -*-
"""Qwen3.8 → 學生分類器（知識蒸餾）：在彩色測試面板上學 Qwen3.8 的判斷，替全部 16,377 片評分。

Qwen3.8-27B 是目前彩色圖最好的判斷者（排行榜 +0.006），但很慢，只評了排名前 5,000 片。
學生 = ConvNeXt-Tiny（lr 1e-4，三場景驗證最不會過擬合的設定），輸入和其他分類器相同的灰階化切圖，
目標 = Qwen3.8 三輪平均分數（soft label；前 5,000 名以外 = 0）。
依影像分 5 折：每折用其他 4 折的面板訓練、預測這一折 → 每片面板都是「沒看過答案」的預測（out-of-fold），
學生學到的是「看起來像 Qwen3.8 會說 Yes 的面板」，可以補上前 5,000 名以外、也能平滑 Qwen3.8 的雜訊。
每輪印出驗證折的 BCE loss 與 AUC（以 Qwen3.8 ≥ 0.5 當正例）→ 觀察過擬合 / 欠擬合。
用法：python student_cls.py [teacher=q38_avg5] [field=hot_stu] [epochs=8] [lr=1e-4]
"""
import json, os, random, sys
import numpy as np
import torch
import torch.nn as nn
import hotspot_cls as H
from color_cls import color_crops

HERE = os.path.dirname(os.path.abspath(__file__))


def train_fold(X, t, tr, va, epochs, lr, seed=0):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = H.build_model("convnext_tiny").cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.3, weight_decay=1e-4)
    steps = epochs * (len(tr) // 128 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    lossf = nn.BCEWithLogitsLoss()
    w = 0.05 + t[tr]                       # 老師分數高的面板多抽一點（正例很少）
    w = w / w.sum()
    yv = (t[va] >= 0.5).astype(int)
    for ep in range(epochs):
        model.train()
        order = np.random.choice(tr, size=len(tr), p=w)
        tot = 0
        for b in range(0, len(order), 128):
            idx = order[b:b + 128]
            xb = torch.from_numpy(np.stack([H.augment(X[i]) for i in idx])).cuda()
            yb = torch.from_numpy(t[idx].astype(np.float32)).cuda()
            loss = lossf(model(xb).squeeze(1), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        p = H.predict(model, X[va])
        vl = float(nn.functional.binary_cross_entropy(torch.tensor(np.clip(p, 1e-6, 1 - 1e-6)),
                                                      torch.tensor(t[va].astype(np.float32))))
        print("  epoch %d train loss %.4f | val loss %.4f  val AUC %.4f" % (
            ep + 1, tot / len(order), vl, H.auc(yv, p) if yv.any() else float("nan")), flush=True)
    return model


def main(teacher, field, epochs, lr):
    path = os.path.join(HERE, "preds_test_tta.json")
    d = json.load(open(path, encoding="utf-8"))
    items = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    t = np.array([d[k][j].get(teacher, 0.0) for k, j in items], float)
    crops = color_crops(d, items)
    X = np.stack([crops[x] for x in items])
    keys = sorted({k for k, _ in items})
    rng = np.random.RandomState(0)
    rng.shuffle(keys)
    fold_of = {k: i % 5 for i, k in enumerate(keys)}
    f = np.array([fold_of[k] for k, _ in items])
    oof = np.zeros(len(items))
    for k in range(5):
        tr, va = np.where(f != k)[0], np.where(f == k)[0]
        print("fold %d：訓練 %d 片 / 驗證 %d 片（老師 ≥ 0.5：%d）" % (k, len(tr), len(va), (t[va] >= 0.5).sum()), flush=True)
        m = train_fold(X, t, tr, va, epochs, lr, seed=k)
        oof[va] = H.predict(m, X[va])
    top = t >= 0.5
    print("學生 OOF vs 老師：AUC %.4f（老師 ≥0.5 當正例），Spearman %.3f" % (
        H.auc(top.astype(int), oof), np.corrcoef(np.argsort(np.argsort(oof)), np.argsort(np.argsort(t)))[0, 1]))
    d = json.load(open(path, encoding="utf-8"))          # 重讀再寫，避免蓋掉別的欄位
    for (k, j), v in zip(items, oof):
        d[k][j][field] = round(float(v), 5)
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote", field)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    main(opts.get("teacher", "q38_avg5"), opts.get("field", "hot_stu"), int(opts.get("epochs", 8)),
         float(opts.get("lr", 1e-4)))
