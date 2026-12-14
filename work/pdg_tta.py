# -*- coding: utf-8 -*-
"""palette-DG（Codex 3 seed，唯一在排行榜贏過的彩色判斷者）的多調色盤 / 多視角推論平均（11/26）。
參考 arXiv 2512.06504（UAV PV 熱像：同一溫度圖畫成多種調色盤，訓練時特徵一致、推論時取平均）：
我們的測試圖只有一種調色盤，但「彩色 → 灰階」的反推曲線有不確定性 → 用 gamma 改變亮度曲線（= 不同調色盤的亮度對應，
和 palette-DG 訓練時的 gamma 0.65–1.55 增強一致）、水平翻轉、外擴邊界（訓練有 zoom 增強）做推論平均。
模型：D:\\codextaiyang\\models\\pv_palette_dg\\pv_palette_dg_all_s{23,47,71}.pt（只讀）。
面板：preds_test_selTC_consq_best.json 的彩色面板（= 現行選片公式的 keys），先重現 hot_pdg 檢查流程一致。
輸出 work/pdg_tta_<view>_scores.json（view = base / gamma / flip / margin / all）
用法：python pdg_tta.py
"""
import json, os, sys
import numpy as np
import torch
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = [__import__("ext_path").dev(r"D:\codextaiyang\models\pv_palette_dg\pv_palette_dg_all_s%d.pt") % s for s in (23, 47, 71)]
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"


def gamma_view(X, g):
    X = X.copy()
    raw = np.clip(X[:, 2], 0.0, 1.0); mapped = np.power(raw, g)
    X[:, 2] = mapped
    local = mapped - np.median(mapped.reshape(len(X), -1), 1)[:, None, None]
    X[:, 1] = local / (np.abs(local).reshape(len(X), -1).max(1)[:, None, None] + 1e-3)
    return X


def predict(models, X, batch=512):
    out = []
    with torch.no_grad():
        for s in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[s:s + batch])).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                p = [torch.sigmoid(m(xb).squeeze(1).float()) for m in models]
            out.append(torch.stack(p).mean(0).cpu().numpy())
    return np.concatenate(out)


def main():
    import syn_eval as SE
    torch.cuda.set_per_process_memory_fraction(0.5)
    C_, d, keys, sel, by, KT, KF = SE.known()
    models = []
    for p in MODELS:
        m = H.build_model(ARCH).cuda().eval(); m.load_state_dict(torch.load(p, map_location="cuda")); models.append(m)
    H.set_crop(64, 96)
    views = {}
    for margin in (0.0, 0.1):
        H.set_margin(margin)
        X = np.zeros((len(keys), 3, 96, 64), np.float32); pos = {x: i for i, x in enumerate(keys)}
        for k in sorted(by):
            gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            polys = [sel[k][j]["points"] for j in by[k]]
            med, std = H.image_stats(gray, polys)
            for j, p in zip(by[k], polys):
                X[pos[(k, j)]] = H.make_input(gray, p, med, std)
        if margin == 0.0:
            views["base"] = predict(models, X)
            views["flip"] = predict(models, X[:, :, :, ::-1].copy())
            for g in (0.75, 1.3):
                views["g%.2f" % g] = predict(models, gamma_view(X, g))
        else:
            views["m10"] = predict(models, X)
        print("margin %.1f 完成" % margin, flush=True)
    pdg = np.array([d[k][j]["hot_pdg"] for k, j in keys])
    print("重現檢查：base vs hot_pdg 皮爾森 %.4f、等級相關 %.4f" % (np.corrcoef(views["base"], pdg)[0, 1],
          np.corrcoef(np.argsort(np.argsort(views["base"])), np.argsort(np.argsort(pdg)))[0, 1]))
    from pdg_blend import rank01
    combos = {"gamma": ["base", "g0.75", "g1.30"], "flip": ["base", "flip"], "margin": ["base", "m10"],
              "all": ["base", "flip", "g0.75", "g1.30", "m10"]}
    for name, vs in [("base", ["base"])] + list(combos.items()):
        s = np.mean([views[v] for v in vs], 0)
        out = {}
        for (k, j), v in zip(keys, s):
            out.setdefault(k, {})[str(j)] = round(float(v), 6)
        json.dump(out, open(os.path.join(HERE, "pdg_tta_%s_scores.json" % name), "w"))
        print("%-6s 和 base 等級相關 %.4f" % (name, np.corrcoef(rank01(s), rank01(views["base"]))[0, 1]), flush=True)


if __name__ == "__main__":
    main()
