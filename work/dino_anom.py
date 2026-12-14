# -*- coding: utf-8 -*-
"""彩色 IR 面板的零樣本異常分數：DINOv2 區塊特徵 + 互評分（參考 MuSc, ICLR 2024；AnomalyDINO, WACV 2025）。

不需要任何標註：同一張圖裡的面板互為參考。每片面板拉正成 224×336（長邊垂直）→ DINOv2-base 區塊特徵（16×24 = 384 個），
每個區塊找「同圖其他面板」所有區塊中最相似的（cos 相似度）→ 區塊異常 = 1 − 最大相似度；
面板分數：
  an_dino  = 最異常的 5% 區塊平均（局部異常）
  an_dinoa = 全部區塊平均（整片和別人不同）
  an_dinoc = CLS 向量到同圖最近 5 片的平均距離（整體外觀）
每張圖內再做穩健標準化（(x − 中位數) / MAD），讓不同影像可比較（同 anomaly.py 的 an_knn）。
排行榜反推的面板上，現有判斷者中異常分數 an_knn 最能分辨真假（AUC 0.718）→ 這是資訊來源不同的新異常判斷者。
用法：python dino_anom.py [field=an_dino]   → side_an_dino*.json（再 merge_side.py）
"""
import json, os, sys
import cv2
import numpy as np
import torch
from transformers import AutoModel
from vlm_hotspot import image_path, read

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
W, H = 224, 336
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def warp(img, poly):
    rect = cv2.minAreaRect(np.asarray(poly, np.float32))
    box = cv2.boxPoints(rect)
    c = box.mean(0)
    box = box[np.argsort(np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0]))]
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, -1, axis=0)
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR)


def robust(x):
    x = np.asarray(x, np.float64)
    mad = np.median(np.abs(x - np.median(x))) + 1e-6
    return (x - np.median(x)) / mad


@torch.no_grad()
def main():
    model = AutoModel.from_pretrained(os.path.join(ROOT, "models", "dinov2-base"), torch_dtype=torch.float16).cuda().eval()
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    out = {"an_dino": [], "an_dinoa": [], "an_dinoc": []}
    keys = [k for k, v in d.items() if any(o.get("color") for o in v)]
    for n, k in enumerate(keys):
        img = read(image_path(k))[:, :, ::-1]          # RGB
        js = [j for j, o in enumerate(d[k]) if o.get("color")]
        crops = np.stack([warp(img, d[k][j]["points"]) for j in js]).astype(np.float32) / 255.0
        x = torch.from_numpy(((crops - MEAN) / STD).transpose(0, 3, 1, 2)).half().cuda()
        toks, cls = [], []
        for b in range(0, len(x), 32):
            h = model(pixel_values=x[b:b + 32]).last_hidden_state
            cls.append(torch.nn.functional.normalize(h[:, 0].float(), dim=-1))
            toks.append(torch.nn.functional.normalize(h[:, 1:].float(), dim=-1))
        T = torch.cat(toks)                               # (P, 384, 768)
        C = torch.cat(cls)                                # (P, 768)
        P, L, D = T.shape
        flat = T.reshape(P * L, D).half()
        owner = torch.arange(P, device="cuda").repeat_interleave(L)
        best = torch.empty(P * L, device="cuda")
        for s in range(0, P * L, 4096):
            sim = flat[s:s + 4096] @ flat.T               # (chunk, P*L)
            sim[owner[s:s + 4096, None] == owner[None, :]] = -1   # 不和自己那片比
            best[s:s + 4096] = sim.max(1).values.float()
        an = (1 - best).reshape(P, L).cpu().numpy()
        q = max(1, int(L * 0.05))
        local = np.sort(an, 1)[:, -q:].mean(1)
        allm = an.mean(1)
        Dc = 1 - (C @ C.T).cpu().numpy()
        np.fill_diagonal(Dc, np.inf)
        kk = min(5, max(1, P - 1))
        cl = np.sort(Dc, 1)[:, :kk].mean(1) if P > 1 else np.zeros(P)
        for name, v in (("an_dino", local), ("an_dinoa", allm), ("an_dinoc", cl)):
            r = robust(v) if P >= 5 else np.zeros(P)
            out[name] += [[k, j, round(float(s), 4)] for j, s in zip(js, r)]
        if (n + 1) % 25 == 0:
            print("  %d / %d 張" % (n + 1, len(keys)), flush=True)
    for name, vals in out.items():
        json.dump({"field": name, "values": vals}, open(os.path.join(HERE, "side_%s.json" % name), "w", encoding="utf-8"))
    print("wrote side_an_dino / an_dinoa / an_dinoc（彩色面板 %d 片）" % len(out["an_dino"]))


if __name__ == "__main__":
    main()
