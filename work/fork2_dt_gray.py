# -*- coding: utf-8 -*-
"""[fork-2] (a) 灰階 gbest8 配方 + dt 溫度通道，三場地留一（11/27 晚，主線交辦）。
配方完全照 gbest8 的驗證版（night_auto.py）：
  lr1aug = timm:convnext_tiny.fb_in22k_ft_in1k、lr 1e-4、HOTSPOT_AUG=blur,shift
  cslr1  = torchvision convnext_small、lr 1e-4
  都是 hotspot_cls.fit（12 輪、AdamW + OneCycle、正樣本過採樣 8 倍、pos_weight = 負/正/4）、seed 0 / 1。
只換輸入通道（快取 = fork2_dtcls.py 的 crops4_gray：0 z、1 local、2 crop/255、3 dt）：
  dtz  = [dt, local, crop]（dt 取代 z；骨幹不用改）
  dt4  = [z, local, crop, dt]（第一層卷積加 1 個輸入通道，新通道權重 = 原 3 通道平均）
場地同 gray_val.py / dt_gray_val.py（fold 0 遠拍密集、fold 1 近拍 G04、fold 2 其他）；
評估：AUC、AP、最佳 F1、每圖 ≤1 / ≤2（同 dt_gray_val.metr），對照 gbest8（of{k}_sw_* 4 個模型）、dt_peak、0.75 gbest8 + 0.25 dt。
模型 / 驗證預測放 D:/AICUP_ext/fork2_dt/。
用法：python fork2_dt_gray.py train var=dtz [tags=lr1aug,cslr1] [seeds=0,1] [folds=0,1,2] [epochs=12]
      python fork2_dt_gray.py eval var=dtz[,dt4]
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import hotspot_cls as H
import fork2_dtcls as D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = D.OUT
VARS = {"dtz": [3, 1, 2], "dt4": [0, 1, 2, 3], "base": [0, 1, 2]}
TAGS = {"lr1aug": ("timm:convnext_tiny.fb_in22k_ft_in1k", 1e-4, "blur,shift"),
        "cslr1": ("convnext_small", 1e-4, "")}
GBEST = ["sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1"]
_build0 = H.build_model


def build4(arch="resnet18"):
    """4 通道版：第一層卷積多 1 個輸入通道（權重 = 原 3 通道平均），其他和 hotspot_cls.build_model 相同。"""
    m = _build0(arch)
    if arch.startswith("timm:"):
        conv = m.stem[0]
        parent, attr = m.stem, "0"
    else:
        conv = m.features[0][0]
        parent, attr = m.features[0], "0"
    new = nn.Conv2d(4, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = conv.weight; new.weight[:, 3:] = conv.weight.mean(1, keepdim=True)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    setattr(parent, attr, new)
    return m


def data(var):
    c = D.load("gray")
    return c["X"][:, VARS[var]].astype(np.float32), c["y"].astype(np.int64), c["ids"]


def oof_path(var, tag, seed, k):
    return os.path.join(OUT, "oof_%s_%s_s%d_f%s.npy" % (var, tag, seed, k))


def train(var, tags, seeds, folds, epochs):
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    X, y, ids = data(var)
    H.build_model = build4 if X.shape[1] == 4 else _build0
    fm = json.load(open(os.path.join(HERE, "folds.json")))
    for k in folds:
        va = np.isin(ids, fm[k]); tr = ~va
        for tag in tags:
            arch, lr, aug = TAGS[tag]
            for seed in seeds:
                if os.path.exists(oof_path(var, tag, seed, k)):
                    continue
                t0 = time.time(); H.AUG_EXTRA = aug
                print("== %s %s seed %d fold %s：train %d（+%d）val %d（+%d）" % (var, tag, seed, k, tr.sum(), y[tr].sum(), va.sum(), y[va].sum()), flush=True)
                m = H.fit(X, y, tr, va, EPOCHS=epochs, arch=arch, seed=seed, lr=lr)
                torch.save(m.state_dict(), os.path.join(OUT, "models", "of%s_%s_%s_s%d.pt" % (k, var, tag, seed)))
                np.save(oof_path(var, tag, seed, k), H.predict(m, X[va]))
                print("   完成 %.0f s" % (time.time() - t0), flush=True)
                del m; torch.cuda.empty_cache()


def dt_peak(ids):
    p = os.path.join(OUT, "gray_dt_peak.npy")
    if not os.path.exists(p):
        import dt_gray_val as DG
        np.save(p, DG.dt_for_dataset(ids))
    return np.load(p)


def evaluate(vars_):
    import gray_val as GV
    from dt_gray_val import metr
    from mix_scores import pct_rank
    H.set_crop(64, 96); H.set_margin(0)
    X3, y, ids = H.load_dataset()
    dt = dt_peak(ids)
    fm = json.load(open(os.path.join(HERE, "folds.json")))
    print("%-22s %-4s %6s %6s %6s %6s %6s" % ("設定", "fold", "AUC", "AP", "F1", "≤1", "≤2"))
    acc = {}
    for k in GV.FOLDS:
        mask = np.isin(ids, fm[k])
        if y[mask].sum() == 0:
            continue
        g = GV.scores(GBEST, k, X3, mask); d = dt[mask]
        rows = [("gbest8", g), ("dt", d), ("gbest8+0.25dt", 0.75 * pct_rank(g) + 0.25 * pct_rank(d))]
        for v in vars_:
            ps = [np.load(oof_path(v, t, s, k)) for t in TAGS for s in (0, 1) if os.path.exists(oof_path(v, t, s, k))]
            if not ps:
                continue
            n = np.mean(ps, 0)
            rows += [("%s(%d)" % (v, len(ps)), n), ("%s+0.25dt" % v, 0.75 * pct_rank(n) + 0.25 * pct_rank(d)),
                     ("gbest8+%s" % v, 0.5 * pct_rank(g) + 0.5 * pct_rank(n)),
                     ("gbest8+%s+0.25dt" % v, 0.375 * pct_rank(g) + 0.375 * pct_rank(n) + 0.25 * pct_rank(d))]
        for nm, s in rows:
            r = metr(y[mask], s, ids[mask]); acc.setdefault(nm, []).append(r)
            print("%-22s %-4s %6.3f %6.3f %6.3f %6.3f %6.3f" % ((nm, k) + r), flush=True)
    for nm, v in acc.items():
        v = np.array(v); print("%-22s 平均 %6.3f %6.3f %6.3f %6.3f %6.3f（%d fold）" % ((nm,) + tuple(v.mean(0)) + (len(v),)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "train":
        train(o.get("var", "dtz"), o.get("tags", "lr1aug,cslr1").split(","), [int(s) for s in o.get("seeds", "0,1").split(",")],
              o.get("folds", "0,1,2").split(","), int(o.get("epochs", 12)))
    else:
        evaluate(o.get("var", "dtz").split(","))
