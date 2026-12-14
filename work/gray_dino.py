# -*- coding: utf-8 -*-
"""灰階 hotspot：凍結 DINOv2-base 特徵 + 邏輯迴歸（10/21 晚上；AnomalyDINO / few-shot 文獻中 DINOv2 特徵在少量標註時泛化較好）。

輸入沿用 hotspot_cls 的面板切圖（64×96，三通道：圖內相對亮度 z、面板內相對亮度、原始灰階），
放大到 224×336 → DINOv2 CLS + 區塊平均（1,536 維），再加「減掉同圖面板中位數」的相對特徵（共 3,072 維）。
驗證：和 gray_val.py 相同的三場景（fold 0 = G02 遠拍、1 = G04 近拍、2 = G01/G03/G09/G08），每個 fold 用其他資料訓練。
並和目前灰階 CNN 組（22k lr1e-4+增強 ×2 + Small lr1e-4 ×2，gbest8 的驗證版）做機率平均。
用法：python gray_dino.py val [C=0.05]       三場景驗證
      python gray_dino.py test [C=0.05]      全部灰階訓練資料訓練 → 測試灰階面板 side_hot_dino.json
"""
import json, os, sys
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import hotspot_cls as H
import gray_val as GV

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CNN = ["sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_M = {}


@torch.no_grad()
def feats(X, bs=128):
    if not _M:
        from transformers import AutoModel
        _M["m"] = AutoModel.from_pretrained(os.path.join(ROOT, "models", "dinov2-base"), torch_dtype=torch.float16).cuda().eval()
    out = []
    for b in range(0, len(X), bs):
        x = torch.from_numpy(X[b:b + bs]).float()
        # 三通道各自拉到 0～1：z/3 ∈ [-3,3]、local ∈ [-1,1]、crop ∈ [0,1]
        x = torch.stack([(x[:, 0] + 3) / 6, (x[:, 1] + 1) / 2, x[:, 2]], 1).clamp(0, 1)
        x = torch.nn.functional.interpolate(x, size=(336, 224), mode="bilinear", align_corners=False)
        h = _M["m"](pixel_values=((x - MEAN) / STD).half().cuda()).last_hidden_state.float()
        out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).cpu().numpy())
    return np.concatenate(out)


def relative(F, ids):
    R = np.empty_like(F)
    for u in np.unique(ids):
        m = ids == u
        R[m] = F[m] - np.median(F[m], 0)
    return np.concatenate([F, R], 1)


def train_feats():
    cache = os.path.join(HERE, "gray_dino_feats.npz")
    X, y, ids = H.load_dataset()
    if os.path.exists(cache):
        F = np.load(cache)["F"]
    else:
        F = feats(X)
        np.savez_compressed(cache, F=F)
    return relative(F, ids), X, y, ids


def fit(F, y, C):
    sc = StandardScaler().fit(F)
    lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(F), y)
    return lambda G: lr.predict_proba(sc.transform(G))[:, 1]


def report(name, s, y, img):
    r = [GV.best_f1(y, s)[0], GV.best_f1(y, GV.capped(s, img, 1))[0], GV.best_f1(y, GV.capped(s, img, 2))[0]]
    return H.auc(y, s), r


def val(C):
    F, X, y, ids = train_feats()
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    rows = {}
    for k in GV.FOLDS:
        te = np.isin(ids, folds[k])
        pd = fit(F[~te], y[~te], C)(F[te])
        pc = GV.scores(CNN, k, X, te)
        for name, s in (("CNN 組（gbest8 驗證版）", pc), ("DINOv2 + 邏輯迴歸", pd),
                        ("CNN 0.75 + DINO 0.25", 0.75 * pc + 0.25 * pd), ("CNN 0.5 + DINO 0.5", 0.5 * pc + 0.5 * pd)):
            a, r = report(name, s, y[te], ids[te])
            rows.setdefault(name, []).append((a, r))
            print("%-24s fold %s  AUC %.4f  F1 全域 %.3f  每圖≤1 %.3f  每圖≤2 %.3f" % (name, k, a, *r), flush=True)
    print("---- 三場景平均（C=%g）" % C)
    for name, v in rows.items():
        print("%-24s AUC %.4f  F1 全域 %.3f  每圖≤1 %.3f  每圖≤2 %.3f" % (
            name, np.mean([a for a, _ in v]), *np.mean([r for _, r in v], 0)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        val(float(o.get("C", 0.05)))
