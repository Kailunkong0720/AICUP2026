# -*- coding: utf-8 -*-
"""彩色 IR 面板的「低秩背景 + 稀疏異常」分數（高光譜異常偵測常用的 RPCA 分解，例：PnP-PBCD 2024、LRASR 系列）。

高光譜方法靠的是每個像素的光譜維度；我們的 IR 只有溫度（偽彩色），沒有光譜可用。
能借用的只有它的背景模型：同一張圖的面板外觀相近 → 把拉正後的面板排成矩陣（每列一片），
RPCA 分解 M = L（低秩：共同的正常外觀）+ S（稀疏：個別面板的異常），面板分數取 S 的能量。
  an_rpca  = S 絕對值最大的 5% 像素平均（局部異常）
  an_rpcae = S 的平均絕對值（整片異常）
每張圖內穩健標準化（同 an_knn / an_dino）。
用法：python rpca_anom.py   → side_an_rpca*.json（再 merge_side.py）
"""
import json, os
import cv2
import numpy as np
import torch
from vlm_hotspot import image_path, read
from dino_anom import warp, robust

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 48, 72


def rpca(M, iters=60):
    m, n = M.shape
    lam = 1 / np.sqrt(max(m, n))
    norm2 = torch.linalg.matrix_norm(M, 2)
    Y = M / torch.maximum(norm2, M.abs().max() / lam)
    mu, rho = 1.25 / norm2, 1.5
    S = torch.zeros_like(M)
    for _ in range(iters):
        U, s, Vh = torch.linalg.svd(M - S + Y / mu, full_matrices=False)
        L = (U * torch.clamp(s - 1 / mu, min=0)) @ Vh
        T = M - L + Y / mu
        S = torch.sign(T) * torch.clamp(T.abs() - lam / mu, min=0)
        Y = Y + mu * (M - L - S)
        mu = mu * rho
        if torch.linalg.norm(M - L - S) / torch.linalg.norm(M) < 1e-6:
            break
    return S


def main():
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    out = {"an_rpca": [], "an_rpcae": []}
    keys = [k for k, v in d.items() if any(o.get("color") for o in v)]
    for n, k in enumerate(keys):
        img = read(image_path(k))
        js = [j for j, o in enumerate(d[k]) if o.get("color")]
        crops = [cv2.resize(warp(img, d[k][j]["points"]), (W, H), interpolation=cv2.INTER_AREA) for j in js]
        M = torch.tensor(np.stack(crops).reshape(len(js), -1), dtype=torch.float64, device="cuda") / 255.0
        if len(js) >= 5:
            S = rpca(M - M.median(0).values).abs().cpu().numpy()
            q = max(1, int(S.shape[1] * 0.05))
            loc, ene = np.sort(S, 1)[:, -q:].mean(1), S.mean(1)
            loc, ene = robust(loc), robust(ene)
        else:
            loc = ene = np.zeros(len(js))
        out["an_rpca"] += [[k, j, round(float(s), 4)] for j, s in zip(js, loc)]
        out["an_rpcae"] += [[k, j, round(float(s), 4)] for j, s in zip(js, ene)]
        if (n + 1) % 50 == 0:
            print("  %d / %d 張" % (n + 1, len(keys)), flush=True)
    for name, vals in out.items():
        json.dump({"field": name, "values": vals}, open(os.path.join(HERE, "side_%s.json" % name), "w", encoding="utf-8"))
    print("wrote side_an_rpca / an_rpcae（彩色面板 %d 片）" % len(out["an_rpca"]))


if __name__ == "__main__":
    main()
