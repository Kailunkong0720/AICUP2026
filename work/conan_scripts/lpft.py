# -*- coding: utf-8 -*-
"""DINOv3 LP-FT（= 本機 lpft_dino3.py，遠端大骨幹版）。
LP：凍結特徵 + probe 同款 LR（StandardScaler 折進線性層）→ 第 0 輪 = probe；
FT：凍結下層、上層小學習率逐層遞減（decay），AdamW wd 0.05、cosine + warmup，
palette-DG 成對視角（灰階 + 上色）+ 0.08 一致性損失 + augment_view 擾動，正樣本過採樣 8 倍、batch 64×2。
每輪印 訓練 loss、留出 G04 的灰階 / 上色 AP、前 n 命中、上色視角驗證 BCE（看過擬合）。
用法：
  python lpft.py xval arch=vith C=0.003 lr=1e-5 freeze=16 [epochs=4] [decay=0.8] [head_lr=2e-5] [seed=0] [mem=0.3]
  python lpft.py train arch=vith C=0.003 lr=1e-5 freeze=16 epochs=E tag=xxx   → results/lpft_<arch>_<tag>_scores.json
"""
import math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import common as K


class Net(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.bb = K.make_model(arch).train()
        self.npre = self.bb.num_prefix_tokens
        self.head = nn.Linear(self.bb.embed_dim * 4 + 4, 1)

    def feats(self, x):
        g = x[:, 2:3].clamp(0, 1)
        g2 = F.interpolate(g, scale_factor=2, mode="bilinear", align_corners=False)
        img = (g2.repeat(1, 3, 1, 1) - K.MEAN.to(x.device)) / K.STD.to(x.device)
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


def param_groups(net, lr, decay, head_lr, wd=0.05, freeze=None):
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
    # 和本機版一致：只微調未凍結的 blocks（最後的 norm、patch embed 等不訓練）
    net.bb.set_grad_checkpointing(CKPT)
    for g in groups:
        g["base"] = g["lr"]
    return groups


def finetune(net, Xg, Xc, y, idx, epochs, lr, decay, head_lr, seed, valid=None, freeze=None):
    from sklearn.metrics import average_precision_score as AP
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    yy = y[idx]; pos = (yy == 1).sum(); neg = (yy == 0).sum()
    wts = np.where(yy == 1, 8.0, 1.0); wts = wts / wts.sum()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos / 4.0], device="cuda"))
    opt = torch.optim.AdamW(param_groups(net, lr, decay, head_lr, freeze=freeze))
    print("可訓練參數 %.0f M（凍結下 %d 層 / 共 %d）" % (sum(p.numel() for g in opt.param_groups for p in g["params"]) / 1e6,
                                                 freeze, len(net.bb.blocks)), flush=True)
    steps = epochs * math.ceil(len(idx) / K.BATCH); warm = max(1, steps // 20); it = 0
    hist = []

    def report(tag, tl):
        if valid is None:
            print(tag, flush=True); return
        n = int(y[valid].sum()); msg = tag; r = {"loss": tl}
        for nm, X_ in (("灰階", Xg[valid]), ("上色", Xc[valid])):
            p = predict(net, X_); top = np.argsort(-p)[:n]
            ap = AP(y[valid], p); hit = int(y[valid][top].sum())
            msg += "｜%s AP %.3f、前 %d 命中 %d" % (nm, ap, n, hit); r[nm] = (ap, hit)
        pc = np.clip(p, 1e-6, 1 - 1e-6); yv = y[valid]
        vb = float(-(yv * np.log(pc) + (1 - yv) * np.log(1 - pc)).mean())
        msg += "｜上色驗證 BCE %.4f" % vb; r["vbce"] = vb
        print(msg, flush=True); hist.append(r)

    report("第 0 輪（LP 初始化）", float("nan"))
    for ep in range(epochs):
        net.train(); chosen = np.random.choice(idx, size=len(idx), p=wts); tot = 0.0; t0 = time.time()
        for b in range(0, len(chosen), K.BATCH):
            ix = chosen[b:b + K.BATCH]
            f = min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * it / steps))
            for g in opt.param_groups:
                g["lr"] = g["base"] * f
            xb = torch.from_numpy(np.concatenate([np.stack([K.augment_view(np.array(Xg[i], np.float32)) for i in ix]),
                                                  np.stack([K.augment_view(np.array(Xc[i], np.float32)) for i in ix])])).cuda()
            yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lo = net(xb).squeeze(1).float()
            lg, lc = lo[:len(ix)], lo[len(ix):]
            loss = 0.5 * (lossf(lg, yb) + lossf(lc, yb)) + K.CONS_W * F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0); opt.step(); it += 1
            tot += float(loss.detach()) * len(ix)
        report("第 %d 輪 loss %.4f（%.0f s）" % (ep + 1, tot / len(chosen), time.time() - t0), tot / len(chosen))
    return hist


def main(mode, arch, C, epochs, lr, decay, head_lr, seed, tag, freeze, mem):
    torch.cuda.set_per_process_memory_fraction(mem)
    d = K.load_bundle("Xg", "Xc", "y", "grp", "tkeys", "Xt")
    Xg, Xc, y, grp = d["Xg"], d["Xc"], d["y"].astype(int), d["grp"]
    Fs = K.all_feats(arch)
    net = Net(arch).cuda()
    L = len(net.bb.blocks); fz = {"half": L // 2, "3q": (3 * L) // 4}.get(freeze, None)
    fz = int(freeze) if fz is None else fz
    if mode == "xval":
        va = np.where(grp == "G04")[0]; tr = np.where(grp != "G04")[0]
        print("%s LP-FT 留出 G04：C=%g lr=%g decay=%g head_lr=%g freeze=%d epochs=%d seed=%d" % (arch, C, lr, decay, head_lr, fz, epochs, seed), flush=True)
        lp_init(net, Fs["Fg"], Fs["Fc"], y, tr, C)
        hist = finetune(net, Xg, Xc, y, tr, epochs, lr, decay, head_lr, seed, va, freeze=fz)
        best = max(range(len(hist)), key=lambda i: hist[i]["上色"][0])
        print("最佳上色 AP 在第 %d 輪：%.3f（第 0 輪 %.3f）" % (best, hist[best]["上色"][0], hist[0]["上色"][0]), flush=True)
        return
    idx = np.arange(len(y))
    print("%s LP-FT 全資料：C=%g lr=%g decay=%g head_lr=%g freeze=%d epochs=%d seed=%d" % (arch, C, lr, decay, head_lr, fz, epochs, seed), flush=True)
    lp_init(net, Fs["Fg"], Fs["Fc"], y, idx, C)
    if epochs:
        finetune(net, Xg, Xc, y, idx, epochs, lr, decay, head_lr, seed, freeze=fz)
    p = predict(net, d["Xt"])
    path = os.path.join(K.RES, "lpft_%s_%s_scores.json" % (arch, tag))
    print("→ %s（%d 片）" % (path, K.to_json(d["tkeys"], p, path)), flush=True)


CKPT = True
if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    CKPT = o.get("ckpt", "1") == "1"            # 梯度檢查點（只省記憶體，不改結果）
    main(sys.argv[1], o.get("arch", "vith"), float(o.get("C", 0.003)), int(o.get("epochs", 4)), float(o.get("lr", 1e-5)),
         float(o.get("decay", 0.8)), float(o.get("head_lr", 2e-5)), int(o.get("seed", 0)), o.get("tag", ""), o.get("freeze", "half"),
         float(o.get("mem", 0.3)))
