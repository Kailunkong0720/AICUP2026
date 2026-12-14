# -*- coding: utf-8 -*-
"""palette-DG 第三版（11/25 晚）：配方完全照 train_pdg.py（排行榜驗證過的彩色 hotspot 判斷者），只把骨幹換成 DINOv3
（Meta 2025，LVD-1689M 自監督 17 億張圖；timm 版權重 timm/convnext_base.dinov3_lvd1689m、timm/vit_base_patch16_dinov3.lvd1689m，
使用者 11/25 同意下載）。DINOv3 的稠密特徵和領域穩健性明顯強於 ImageNet-22k → 期待「灰階訓練 → 真實彩色測試」的落差變小。
第二視角 = 舊版快取（D:\\codextaiyang\\cache\\pv_color_panel_views_v1.npz，測試調色盤重新上色），不用 pdg2 的 sim_color（11/7 已證實會過擬合）。
用法：
  python train_pdg3.py xval arch=cnb [excl=G04] [seed=101]     留出一個場地，每輪印灰階 / 上色視角的 AP 與命中（舊配方 ConvNeXt-Tiny 約 .83）
  python train_pdg3.py train arch=cnb [seeds=101,202,303]      全資料 → runs/pdg3_<arch>_s<seed>.pt
  python train_pdg3.py score arch=cnb [seeds=...]               彩色測試面板 → pdg3_<arch>_scores.json（{影像: {面板序號: 分數}}，給 syn_eval.py）
arch：cnb = convnext_base.dinov3_lvd1689m（lr 1e-4）；vitb = vit_base_patch16_dinov3.lvd1689m（輸入放大 2 倍、lr 5e-5）；
      tiny = 原本的 convnext_tiny.fb_in22k_ft_in1k（對照）
"""
import json, math, os, random, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import hotspot_cls as H
from train_pdg import augment_view, CACHE, EPOCHS, BATCH, CONS_W

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARCHS = {"cnb": ("timm:convnext_base.dinov3_lvd1689m", 1, 1e-4),
         "vitb": ("timm:vit_base_patch16_dinov3.lvd1689m", 2, 5e-5),
         "tiny": ("timm:convnext_tiny.fb_in22k_ft_in1k", 1, 1e-4)}


class Up(nn.Module):
    def __init__(self, m, s):
        super().__init__(); self.m, self.s = m, s

    def forward(self, x):
        return self.m(F.interpolate(x, scale_factor=self.s, mode="bilinear", align_corners=False) if self.s != 1 else x)


def build(arch):
    name, up, _ = ARCHS[arch]
    return Up(H.build_model(name), up)


def fit(arch, Xg, Xc, y, idx, seed, valid=None):
    lr = ARCHS[arch][2]
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
    yy = y[idx]; pos = (yy == 1).sum(); neg = (yy == 0).sum()
    wts = np.where(yy == 1, 8.0, 1.0); wts = wts / wts.sum()
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos / 4.0], device="cuda"))
    model = build(arch).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=EPOCHS * math.ceil(len(idx) / BATCH))
    for ep in range(EPOCHS):
        model.train(); chosen = np.random.choice(idx, size=len(idx), p=wts); tot = 0.0
        for b in range(0, len(chosen), BATCH):
            ix = chosen[b:b + BATCH]
            xb = torch.from_numpy(np.concatenate([np.stack([augment_view(np.array(Xg[i], np.float32)) for i in ix]),
                                                  np.stack([augment_view(np.array(Xc[i], np.float32)) for i in ix])])).cuda()
            yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lo = model(xb).squeeze(1).float()
            lg, lc = lo[:len(ix)], lo[len(ix):]
            loss = 0.5 * (lossf(lg, yb) + lossf(lc, yb)) + CONS_W * F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tot += float(loss.detach()) * len(ix)
        msg = "%s seed %d epoch %d loss %.4f" % (arch, seed, ep + 1, tot / len(chosen))
        if valid is not None:
            from sklearn.metrics import average_precision_score as AP
            n = int(y[valid].sum())
            for nm, X_ in (("灰階", Xg[valid]), ("上色", Xc[valid])):
                p = H.predict(model, np.array(X_, np.float32))
                top = np.argsort(-p)[:n]
                msg += "｜%s AP %.3f、前 %d 命中 %d" % (nm, AP(y[valid], p), n, int(y[valid][top].sum()))
        print(msg, flush=True)
    return model


def load():
    torch.cuda.set_per_process_memory_fraction(0.55)
    H.set_crop(64, 96); H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    c = np.load(CACHE, allow_pickle=False)
    Xc, yc, idc = c["X_color"], c["y"], c["ids"]
    assert np.array_equal(y.astype(np.uint8), yc) and np.array_equal(ids.astype(str), idc.astype(str)), "views misaligned"
    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    return Xg, Xc, y, ids


def run_xval(arch, excl, seed):
    import quad_refine as Q
    Xg, Xc, y, ids = load()
    g = Q.groups(); grp = np.array([g.get(str(i), "?") for i in ids])
    va = np.where(grp == excl)[0]; tr = np.where(grp != excl)[0]
    print("%s 留出 %s：%d 片、%d 正樣本；訓練 %d 片、%d 正樣本" % (arch, excl, len(va), y[va].sum(), len(tr), y[tr].sum()), flush=True)
    fit(arch, Xg, Xc, y, tr, seed, va)


def run_train(arch, seeds):
    Xg, Xc, y, ids = load()
    for seed in seeds:
        m = fit(arch, Xg, Xc, y, np.arange(len(y)), seed)
        torch.save(m.state_dict(), os.path.join(HERE, "runs", "pdg3_%s_s%d.pt" % (arch, seed)))
        del m; torch.cuda.empty_cache()
    print("done", arch, seeds, flush=True)


def run_score(arch, seeds):
    H.set_crop(64, 96); H.set_margin(0)
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    ms = []
    for s in seeds:
        m = build(arch)
        m.load_state_dict(torch.load(os.path.join(HERE, "runs", "pdg3_%s_s%d.pt" % (arch, s)), map_location="cpu", weights_only=True))
        ms.append(m.cuda().eval())
    out, per = {}, []
    for k in sorted(d):
        v = d[k]
        js = [j for j, o in enumerate(v) if o.get("color")]
        if not js:
            continue
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [v[j]["points"] for j in js])
        X = np.stack([H.make_input(gray, v[j]["points"], med, std) for j in js])
        P = np.stack([H.predict(m, X) for m in ms])
        per.append(P)
        for a, j in enumerate(js):
            out.setdefault(k, {})[str(j)] = round(float(P[:, a].mean()), 6)
    path = os.path.join(HERE, "pdg3_%s_scores.json" % arch)
    json.dump(out, open(path, "w", encoding="utf-8"))
    A = np.concatenate(per, 1)
    print("→ %s（%d 片）；seed 間相關 %s" % (path, A.shape[1], np.round(np.corrcoef(A), 3).tolist() if len(ms) > 1 else "-"), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    arch = o.get("arch", "cnb")
    seeds = [int(x) for x in o.get("seeds", "101,202,303").split(",")]
    {"xval": lambda: run_xval(arch, o.get("excl", "G04"), int(o.get("seed", 101))),
     "train": lambda: run_train(arch, seeds), "score": lambda: run_score(arch, seeds)}[sys.argv[1]]()
