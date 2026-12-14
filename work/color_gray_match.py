# -*- coding: utf-8 -*-
"""測試集彩色 IR ↔ 灰階 IR 是否拍到同一個場地（11/17 晚，找 hotspot 突破口）。
10/29 只查過測試 ↔ 訓練（按場地切，幾乎沒對上）；彩色 ↔ 灰階（都在測試集）從沒查過。
如果同一片面板在灰階圖也出現，就能把灰階 hotspot 分類器（灰階驗證 F1 .8～.95）的分數傳到彩色面板。
步驟：彩色圖轉回亮度（ir_color.normalize_ir，和流程相同）→ DINOv2-base 全圖 CLS + 平均 patch 特徵 → 每張彩色圖取最像的 5 張灰階圖
→ SIFT + RANSAC 單應性驗證（內點數），列出內點 ≥ 30 的配對。
用法：python color_gray_match.py  → color_gray_match.json
"""
import json, os, sys
import numpy as np
import cv2
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from build_fg_refined_submission import is_color, imread


def to_gray(img):
    if is_color(img):
        from ir_color import normalize_ir
        g = normalize_ir(img)
        return g if g.ndim == 2 else cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def main():
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    col = sorted(k for k, v in kinds.items() if v.startswith("IRcol"))
    gry = sorted(k for k, v in kinds.items() if v.startswith("IRgray"))
    G = {k: to_gray(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))) for k in col + gry}
    from transformers import AutoModel
    m = AutoModel.from_pretrained(os.path.join(ROOT, "models", "dinov2-base")).cuda().eval().half()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda().half(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda().half()
    emb = {}
    with torch.no_grad():
        for k, g in G.items():
            x = cv2.resize(g, (448, 364)).astype(np.float32) / 255
            t = torch.from_numpy(np.stack([x] * 3)).unsqueeze(0).cuda().half()
            h = m(pixel_values=(t - mean) / std).last_hidden_state[0]
            v = torch.cat([h[0], h[1:].mean(0)]).float()
            emb[k] = (v / v.norm()).cpu().numpy()
    E_g = np.stack([emb[k] for k in gry])
    sift = cv2.SIFT_create(4000)
    feat = {}

    def F(k):
        if k not in feat:
            feat[k] = sift.detectAndCompute(cv2.equalizeHist(G[k]), None)
        return feat[k]
    bf = cv2.BFMatcher()
    res = []
    for c in col:
        sims = E_g @ emb[c]
        for gi in np.argsort(-sims)[:5]:
            g = gry[gi]
            ka, da = F(c); kb, db = F(g)
            if da is None or db is None or len(ka) < 10 or len(kb) < 10:
                continue
            mt = [a for a, b in bf.knnMatch(da, db, k=2) if a.distance < 0.75 * b.distance]
            inl = 0
            if len(mt) >= 12:
                A = np.float32([ka[x.queryIdx].pt for x in mt]); B = np.float32([kb[x.trainIdx].pt for x in mt])
                H, mask = cv2.findHomography(A, B, cv2.RANSAC, 4.0)
                inl = int(mask.sum()) if mask is not None else 0
            res.append(dict(color=c, gray=g, sim=round(float(sims[gi]), 3), good=len(mt), inliers=inl))
    json.dump(res, open(os.path.join(HERE, "color_gray_match.json"), "w"), indent=0)
    best = {}
    for r in res:
        if r["color"] not in best or r["inliers"] > best[r["color"]]["inliers"]:
            best[r["color"]] = r
    inl = np.array([b["inliers"] for b in best.values()])
    print("彩色 %d 張：最佳灰階配對內點 ≥ 30：%d 張、≥ 60：%d 張、≥ 100：%d 張；內點中位 %d" % (
        len(best), (inl >= 30).sum(), (inl >= 60).sum(), (inl >= 100).sum(), np.median(inl)))
    for b in sorted(best.values(), key=lambda r: -r["inliers"])[:12]:
        print("  ", b["color"].split("/")[-1], "↔", b["gray"].split("/")[-1], "sim", b["sim"], "good", b["good"], "inliers", b["inliers"])


if __name__ == "__main__":
    main()
