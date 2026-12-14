# -*- coding: utf-8 -*-
"""palette-DG 全資料模型（照 D:\\codextaiyang\\src\\train_pv_palette_dg.py 的 run_final，Codex 平行實驗；排行榜 +0.0030 已驗證）。

成對訓練：同一片標註面板的灰階切圖 + 用測試調色盤重新上色後再轉回灰階的切圖（快取 D:\\codextaiyang\\cache\\pv_color_panel_views_v1.npz，
由 work/color_val/IR 產生），兩個視角各算 BCE，加 0.08 × 預測一致性（smooth L1）；擾動 = hotspot_cls.augment
（blur, shift, contrast, zoom, sharp）+ gamma 0.65～1.55（80%）+ 雜訊（35%）。ConvNeXt-Tiny-22k、AdamW lr 1e-4（OneCycle）、
weight decay 0.01、batch 64 × 2 視角、正樣本過採樣 8 倍、9 輪（Codex 三場景驗證的最佳輪數中位數）。
用法：python train_pdg.py seeds=101,202,303   → runs/pdg_all_s<seed>.pt
"""
import json, math, os, random, sys
import numpy as np
import torch
import torch.nn.functional as F
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = __import__("ext_path").dev(r"D:\codextaiyang\cache\pv_color_panel_views_v1.npz")
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
EPOCHS, LR, BATCH, CONS_W = 9, 1e-4, 64, 0.08


def augment_view(x):
    x = H.augment(x.astype(np.float32, copy=False))
    if random.random() < 0.80:
        mapped = np.power(np.clip(x[2], 0.0, 1.0), random.uniform(0.65, 1.55))
        x[2] = mapped
        local = mapped - float(np.median(mapped))
        x[1] = local / (np.abs(local).max() + 1e-3)
    if random.random() < 0.35:
        x[0] += np.random.normal(0, random.uniform(0.005, 0.04), x[0].shape).astype(np.float32)
        x[1] += np.random.normal(0, random.uniform(0.005, 0.03), x[1].shape).astype(np.float32)
    return np.clip(x, -3.0, 3.0).astype(np.float32, copy=False)


def main(seeds):
    torch.cuda.set_per_process_memory_fraction(0.9)
    H.set_crop(64, 96); H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    c = np.load(CACHE, allow_pickle=False)
    Xc, yc, idc = c["X_color"], c["y"], c["ids"]
    assert np.array_equal(y.astype(np.uint8), yc) and np.array_equal(ids.astype(str), idc.astype(str)), "views misaligned"
    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    idx = np.arange(len(y))
    pos, neg = idx[y == 1], idx[y == 0]
    wts = np.where(y == 1, 8.0, 1.0); wts /= wts.sum()
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([len(neg) / len(pos) / 4.0], device="cuda"))
    for seed in seeds:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
        model = H.build_model(ARCH).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * math.ceil(len(idx) / BATCH))
        for ep in range(EPOCHS):
            model.train(); chosen = np.random.choice(idx, size=len(idx), p=wts); tot = 0.0
            for b in range(0, len(chosen), BATCH):
                ix = chosen[b:b + BATCH]
                xb = torch.from_numpy(np.concatenate([np.stack([augment_view(Xg[i]) for i in ix]),
                                                      np.stack([augment_view(Xc[i]) for i in ix])])).cuda()
                yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lo = model(xb).squeeze(1).float()
                lg, lc = lo[:len(ix)], lo[len(ix):]
                loss = 0.5 * (lossf(lg, yb) + lossf(lc, yb)) + CONS_W * F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
                tot += float(loss.detach()) * len(ix)
            print("seed %d epoch %d loss %.4f" % (seed, ep + 1, tot / len(chosen)), flush=True)
        torch.save(model.state_dict(), os.path.join(HERE, "runs", "pdg_all_s%d.pt" % seed))
        del model; torch.cuda.empty_cache()
    print("done", seeds)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main([int(s) for s in o.get("seeds", "101,202,303").split(",")])
