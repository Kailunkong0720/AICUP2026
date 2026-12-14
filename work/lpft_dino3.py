# -*- coding: utf-8 -*-
"""DINOv3 微調救援：LP-FT（Kumar et al., ICLR 2022「Fine-Tuning can Distort Pretrained Features」）（11/25 晚）。
失敗診斷：train_pdg3.py 直接微調 DINOv3（ConvNeXt-B lr 1e-4、ViT-B lr 5e-5）留出 G04 時第 3 輪起 AP 崩到 0.1～0.2、loss 0.07 →
訓練集 228 個 hotspot 中 190 個是 G02 同一片實體面板（不同畫面），大模型 + 隨機分類頭 + 大學習率幾輪就背下來。
同一骨幹凍結 + 強正則線性分類器（dino3_probe.py）卻很好（ViT-L 上色 AP 0.835）→ 特徵是好的，壞在微調方式。
救法：
  1. LP：先用凍結特徵擬合 dino3_probe 同款邏輯迴歸（StandardScaler + L2，C 同 probe），把標準化折進線性層 → 第 0 輪 = probe
  2. FT：整個網路小學習率微調（最上層 base_lr，往下每層 × decay；分類頭 head_lr），AdamW wd 0.05、cosine、
     palette-DG 同款成對視角（灰階 + 測試調色盤上色）+ 0.08 一致性損失 + 擾動，每輪看留出 G04 的 AP，挑輪數
特徵同 dino3_probe：灰階通道放大 2 倍 → CLS、patch 平均、patch 最大、最熱 patch + 4 個亮度純量。
用法：
  python lpft_dino3.py xval arch=vitl [C=0.003] [epochs=4] [lr=1e-5] [decay=0.8] [head_lr=2e-5] [freeze=12]
  python lpft_dino3.py train arch=vitl epochs=E [seed=0] [tag=]   全資料 → runs/lpft_<arch><tag>.pt，並對彩色測試面板打分 → lpft_<arch><tag>_scores.json
"""
import json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import hotspot_cls as H
import dino3_probe as D
from train_pdg import CACHE, augment_view, BATCH, CONS_W

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Net(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.bb = timm.create_model(D.NAMES[arch], pretrained=True, num_classes=0)
        self.npre = self.bb.num_prefix_tokens
        self.head = nn.Linear(self.bb.embed_dim * 4 + 4, 1)

    def feats(self, x):
        g = x[:, 2:3].clamp(0, 1)
        g2 = F.interpolate(g, scale_factor=2, mode="bilinear", align_corners=False)
        img = (g2.repeat(1, 3, 1, 1) - MEAN.to(x.device)) / STD.to(x.device)
        t = self.bb.forward_features(img).float()
        cls, pt = t[:, 0], t[:, self.npre:]
        heat = F.avg_pool2d(g2, 16).flatten(1)
        hot = pt[torch.arange(len(pt), device=x.device), heat.argmax(1)]
        sc = torch.stack([x[:, 0].mean((1, 2)), x[:, 0].amax((1, 2)), x[:, 1].amax((1, 2)),
                          torch.quantile(x[:, 1].flatten(1).float(), 0.98, dim=1)], 1) * 10
        return torch.cat([cls, pt.mean(1), pt.amax(1), hot, sc.float()], 1)

    def forward(self, x):
        return self.head(self.feats(x))


def lp_init(net, Fg, Fc, y, idx, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xf = np.concatenate([Fg[idx], Fc[idx]]); yy = np.concatenate([y[idx], y[idx]])
    sc = StandardScaler().fit(Xf)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(Xf), yy)
    w = clf.coef_[0] / sc.scale_; b = clf.intercept_[0] - float((clf.coef_[0] * sc.mean_ / sc.scale_).sum())
    with torch.no_grad():
        net.head.weight.copy_(torch.tensor(w, dtype=torch.float32)[None]); net.head.bias.fill_(b)


def predict(net, X, bs=256):
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(X), bs):
            x = torch.from_numpy(np.asarray(X[b:b + bs], np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out.append(torch.sigmoid(net(x).float()).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def frozen_feats(arch, Xg, Xc):
    cache = os.path.join(HERE, "runs", "dino3_feats_%s.npz" % arch)
    if os.path.exists(cache):
        z = np.load(cache); return z["Fg"], z["Fc"]
    m = timm.create_model(D.NAMES[arch], pretrained=True, num_classes=0).cuda().eval()
    Fg, Fc = D.feats(m, arch, Xg), D.feats(m, arch, Xc)
    np.savez(cache, Fg=Fg, Fc=Fc)
    del m; torch.cuda.empty_cache()
    return Fg, Fc


def param_groups(net, lr, decay, head_lr, wd=0.05, freeze=None):
    """freeze=K：最下面 K 層（和 patch embed 等）凍結不訓練（省記憶體，也是正則化：下層學習率本來就 × decay^12 ≈ 0.07）。"""
    blocks = net.bb.blocks; L = len(blocks)
    freeze = L // 2 if freeze is None else freeze
    groups = [{"params": list(net.head.parameters()), "lr": head_lr, "weight_decay": 0.0}]
    for i, blk in enumerate(blocks):
        if i < freeze:
            continue
        groups.append({"params": list(blk.parameters()), "lr": lr * decay ** (L - 1 - i), "weight_decay": wd})
    seen = {id(p) for g in groups for p in g["params"]}
    for p in net.bb.parameters():
        if id(p) not in seen:
            p.requires_grad_(False)
    if freeze == 0:
        rest = [p for p in net.bb.parameters() if id(p) not in seen]
        for p in rest:
            p.requires_grad_(True)
        groups.append({"params": rest, "lr": lr * decay ** L, "weight_decay": wd})
    # 梯度檢查點：ViT-L 一批 256 張（兩視角）不開會 OOM（11/25 lpft_x1）
    net.bb.set_grad_checkpointing(True)
    for g in groups:
        g["base"] = g["lr"]
    return groups


def finetune(net, Xg, Xc, y, idx, epochs, lr, decay, head_lr, seed, valid=None, freeze=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    yy = y[idx]; pos = (yy == 1).sum(); neg = (yy == 0).sum()
    wts = np.where(yy == 1, 8.0, 1.0); wts = wts / wts.sum()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos / 4.0], device="cuda"))
    opt = torch.optim.AdamW(param_groups(net, lr, decay, head_lr, freeze=freeze))
    steps = epochs * math.ceil(len(idx) / BATCH); warm = max(1, steps // 20); it = 0

    def report(tag):
        if valid is None:
            return
        from sklearn.metrics import average_precision_score as AP
        n = int(y[valid].sum()); msg = tag
        for nm, X_ in (("灰階", Xg[valid]), ("上色", Xc[valid])):
            p = predict(net, X_); top = np.argsort(-p)[:n]
            msg += "｜%s AP %.3f、前 %d 命中 %d" % (nm, AP(y[valid], p), n, int(y[valid][top].sum()))
        print(msg, flush=True)

    report("第 0 輪（LP 初始化）")
    for ep in range(epochs):
        net.train(); chosen = np.random.choice(idx, size=len(idx), p=wts); tot = 0.0; t0 = time.time()
        for b in range(0, len(chosen), BATCH):
            ix = chosen[b:b + BATCH]
            f = min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * it / steps))
            for g in opt.param_groups:
                g["lr"] = g["base"] * f
            xb = torch.from_numpy(np.concatenate([np.stack([augment_view(np.array(Xg[i], np.float32)) for i in ix]),
                                                  np.stack([augment_view(np.array(Xc[i], np.float32)) for i in ix])])).cuda()
            yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lo = net(xb).squeeze(1).float()
            lg, lc = lo[:len(ix)], lo[len(ix):]
            loss = 0.5 * (lossf(lg, yb) + lossf(lc, yb)) + CONS_W * F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); it += 1
            tot += float(loss.detach()) * len(ix)
        report("第 %d 輪 loss %.4f（%.0f s）" % (ep + 1, tot / len(chosen), time.time() - t0))
        if valid is None:
            print("第 %d 輪 loss %.4f（%.0f s）" % (ep + 1, tot / len(chosen), time.time() - t0), flush=True)


def setup():
    H.set_crop(64, 96); H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    c = np.load(CACHE, allow_pickle=False)
    Xc = c["X_color"]
    assert np.array_equal(ids.astype(str), c["ids"].astype(str))
    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    return Xg, Xc, y, ids


def main(mode, arch, C, epochs, lr, decay, head_lr, seed, tag):
    torch.cuda.set_per_process_memory_fraction(0.5)
    Xg, Xc, y, ids = setup()
    Fg, Fc = frozen_feats(arch, Xg, Xc)
    net = Net(arch).cuda()
    if mode == "xval":
        import quad_refine as Q
        g = Q.groups(); grp = np.array([g.get(str(i), "?") for i in ids])
        va = np.where(grp == "G04")[0]; tr = np.where(grp != "G04")[0]
        print("%s LP-FT 留出 G04：C=%g lr=%g decay=%g head_lr=%g" % (arch, C, lr, decay, head_lr), flush=True)
        lp_init(net, Fg, Fc, y, tr, C)
        finetune(net, Xg, Xc, y, tr, epochs, lr, decay, head_lr, seed, va, freeze=FREEZE)
        return
    idx = np.arange(len(y))
    lp_init(net, Fg, Fc, y, idx, C)
    if epochs:
        finetune(net, Xg, Xc, y, idx, epochs, lr, decay, head_lr, seed, freeze=FREEZE)
    torch.save(net.state_dict(), os.path.join(HERE, "runs", "lpft_%s%s.pt" % (arch, tag)))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    out = {}
    for k in sorted(d):
        v = d[k]; js = [j for j, o in enumerate(v) if o.get("color")]
        if not js:
            continue
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [v[j]["points"] for j in js])
        p = predict(net, np.stack([H.make_input(gray, v[j]["points"], med, std) for j in js]))
        for j, s in zip(js, p):
            out.setdefault(k, {})[str(j)] = round(float(s), 6)
    path = os.path.join(HERE, "lpft_%s%s_scores.json" % (arch, tag))
    json.dump(out, open(path, "w", encoding="utf-8"))
    print("→ %s（%d 片）" % (path, sum(len(v) for v in out.values())), flush=True)


FREEZE = None
if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    FREEZE = int(o["freeze"]) if "freeze" in o else None
    main(sys.argv[1], o.get("arch", "vitl"), float(o.get("C", 0.003)), int(o.get("epochs", 4)), float(o.get("lr", 1e-5)),
         float(o.get("decay", 0.8)), float(o.get("head_lr", 2e-5)), int(o.get("seed", 0)), o.get("tag", ""))
