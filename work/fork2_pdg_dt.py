# -*- coding: utf-8 -*-
"""[fork-2] (b) palette-DG + dt 溫度通道（11/27 晚，主線交辦）。
配方複製自 D:\\codextaiyang\\src\\train_pv_palette_dg.py（原檔只讀不改）：灰階切圖 + 測試調色盤上色再轉回灰階的同一片面板成對訓練，
兩視角各算 BCE + 0.08 × 預測一致性（smooth L1）；擾動 = hotspot_cls.augment（blur, shift, contrast, zoom, sharp）+ gamma 0.65～1.55（80%）
+ 雜訊（35%）；ConvNeXt-Tiny-22k、AdamW lr 1e-4（OneCycle）、wd 0.01、batch 64 × 2 視角、正樣本過採樣 8 倍、梯度裁切 2.0、bf16。
驗證：三場地留一（fold 0/1/2）、seed 23、12 輪，用留出的「上色視角」AP 選輪（同 Codex），同時印灰階視角；全資料 3 seed（23 / 47 / 71）、9 輪。
只換輸入通道（快取 = fork2_dtcls.py 的 crops4_gray / crops4_color：0 z、1 local、2 crop/255、3 dt）：
  dtz = [dt, local, crop]；dt4 = [z, local, crop, dt]（第一層卷積 4 通道，同 fork2_dt_gray.build4）。
  gamma 擾動同原配方只改 crop 通道並重算 local；dt 通道依同一個 gamma 重算：dt' = (crop' − 中位) / 原尺度 不成立（G_n、G_0 是整張圖的），
  所以 dt 通道只跟著翻轉 / 模糊 / 縮放 / 位移 / 雜訊走（dtz 版放在第 0 通道時同時吃 z 通道原本的對比擾動）。
對照：Codex 原版每 fold 結果 D:\\codextaiyang\\results\\pv_palette_dg_f<k>_s23.json。
輸出：D:/AICUP_ext/fork2_dt/pdg_<var>_f<k>_s23.json、pdg_<var>_all_s<seed>.pt；
     全資料模型對彩色測試面板打分 → work/fork2_pdg<var>_scores.json（格式同 dt_dt_peak_scores.json）
用法：python fork2_pdg_dt.py cv var=dtz [folds=0,1,2]
      python fork2_pdg_dt.py final var=dtz [seeds=23,47,71]
      python fork2_pdg_dt.py score var=dtz
"""
import json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import hotspot_cls as H
import fork2_dtcls as D
import fork2_dt_gray as G

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = D.OUT
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
EPOCHS, FINAL_EPOCHS, BATCH, LR, CONS_W = 12, 9, 64, 1e-4, 0.08


def augment_view(x, var):
    """= Codex augment_view；crop 通道位置依版本（dtz / dt4 都在第 2 通道），local 在第 1 通道。"""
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


def views(var):
    g, c = D.load("gray"), D.load("color")
    assert np.array_equal(g["y"], c["y"]) and np.array_equal(g["ids"], c["ids"])
    ch = G.VARS[var]
    return g["X"][:, ch], c["X"][:, ch], g["y"].astype(np.int64), g["ids"]


def build(var):
    return (G.build4 if len(G.VARS[var]) == 4 else G._build0)(ARCH)


def predict(model, X, bs=384):
    model.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(X), bs):
            xb = torch.from_numpy(np.asarray(X[b:b + bs], np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out.append(torch.sigmoid(model(xb).squeeze(1).float()).cpu().numpy())
    return np.concatenate(out)


def metrics(y, s, ids):
    import gray_val as GV
    from dt_gray_val import metr
    return dict(zip(("auc", "ap", "f1", "cap1", "cap2"), metr(y, s, ids)))


def fit(var, Xg, Xc, y, idx, seed, epochs, val=None, ids=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    model = build(var).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * math.ceil(len(idx) / BATCH))
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([len(neg) / max(len(pos), 1) / 4.0], device="cuda"))
    w = np.where(y[idx] == 1, 8.0, 1.0); w /= w.sum()
    best, hist = (-1, None, 0), []
    for ep in range(epochs):
        model.train(); chosen = np.random.choice(idx, size=len(idx), replace=True, p=w); tot = 0.0; t0 = time.time()
        for b in range(0, len(chosen), BATCH):
            ix = chosen[b:b + BATCH]
            xb = torch.from_numpy(np.concatenate([np.stack([augment_view(Xg[i], var) for i in ix]),
                                                  np.stack([augment_view(Xc[i], var) for i in ix])])).cuda()
            yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lo = model(xb).squeeze(1).float()
            lg, lc = lo[:len(ix)], lo[len(ix):]
            loss = 0.5 * (lossf(lg, yb) + lossf(lc, yb)) + CONS_W * F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tot += float(loss.detach()) * len(ix)
        row = {"epoch": ep + 1, "loss": round(tot / len(chosen), 5), "sec": round(time.time() - t0)}
        if val is not None:
            pc, pg = predict(model, Xc[val]), predict(model, Xg[val])
            row["color"] = metrics(y[val], pc, ids[val]); row["gray"] = metrics(y[val], pg, ids[val])
            if row["color"]["ap"] > best[0]:
                best = (row["color"]["ap"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep + 1, pc, pg)
        hist.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
    return model, best, hist


def cv(var, folds):
    Xg, Xc, y, ids = views(var)
    fm = json.load(open(os.path.join(HERE, "folds.json")))
    for k in folds:
        out = os.path.join(OUT, "pdg_%s_f%s_s23.json" % (var, k))
        if os.path.exists(out):
            continue
        val = np.isin(ids, fm[k]); idx = np.flatnonzero(~val)
        print("== pdg %s fold %s：train %d（+%d）val %d（+%d）" % (var, k, len(idx), y[idx].sum(), val.sum(), y[val].sum()), flush=True)
        model, best, hist = fit(var, Xg, Xc, y, idx, 23, EPOCHS, val=np.flatnonzero(val), ids=ids)
        np.save(os.path.join(OUT, "pdg_%s_f%s_s23_color.npy" % (var, k)), best[3]); np.save(os.path.join(OUT, "pdg_%s_f%s_s23_gray.npy" % (var, k)), best[4])
        json.dump({"var": var, "fold": k, "best_epoch": best[2], "history": hist}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        del model; torch.cuda.empty_cache()
    summary(var)


def summary(var):
    print("%-8s %-4s %-6s %6s %6s %6s %6s %6s" % ("版本", "fold", "視角", "AUC", "AP", "F1", "≤1", "≤2"))
    acc = {}
    for k in ("0", "1", "2"):
        rows = []
        cp = __import__("ext_path").dev(r"D:\codextaiyang\results\pv_palette_dg_f%s_s23.json") % k
        if os.path.exists(cp):
            r = json.load(open(cp, encoding="utf-8"))
            for dom, nm in (("pseudo_color", "color"), ("gray", "gray")):
                m = r[dom]; rows.append(("codex", nm, (m["auc"], m["ap"], m["f1_best"], m["f1_cap1"], m["f1_cap2"])))
        p = os.path.join(OUT, "pdg_%s_f%s_s23.json" % (var, k))
        if os.path.exists(p):
            r = json.load(open(p, encoding="utf-8")); h = r["history"][r["best_epoch"] - 1]
            for nm in ("color", "gray"):
                m = h[nm]; rows.append((var, nm, (m["auc"], m["ap"], m["f1"], m["cap1"], m["cap2"])))
        for v, nm, m in rows:
            acc.setdefault((v, nm), []).append(m)
            print("%-8s %-4s %-6s %6.3f %6.3f %6.3f %6.3f %6.3f" % ((v, k, nm) + tuple(m)))
    for (v, nm), m in acc.items():
        print("%-8s 平均 %-6s %6.3f %6.3f %6.3f %6.3f %6.3f（%d fold）" % ((v, nm) + tuple(np.mean(m, 0)) + (len(m),)))


def final(var, seeds):
    Xg, Xc, y, ids = views(var)
    for seed in seeds:
        p = os.path.join(OUT, "pdg_%s_all_s%d.pt" % (var, seed))
        if os.path.exists(p):
            continue
        print("== pdg %s 全資料 seed %d" % (var, seed), flush=True)
        model, _, _ = fit(var, Xg, Xc, y, np.arange(len(y)), seed, FINAL_EPOCHS)
        torch.save(model.state_dict(), p)
        del model; torch.cuda.empty_cache()


def score(var, seeds=(23, 47, 71)):
    t = D.load("test"); X = t["X"][:, G.VARS[var]]
    ps = []
    for seed in seeds:
        m = build(var); m.load_state_dict(torch.load(os.path.join(OUT, "pdg_%s_all_s%d.pt" % (var, seed)), map_location="cpu"))
        ps.append(predict(m.cuda(), X)); del m
    p = np.mean(ps, 0); out = {}
    for key, s in zip(t["keys"], p):
        k, j = str(key).rsplit("|", 1); out.setdefault(k, {})[j] = round(float(s), 6)
    path = os.path.join(HERE, "fork2_pdg%s_scores.json" % var)
    json.dump(out, open(path, "w", encoding="utf-8"))
    print("→ %s（%d 片）" % (path, len(p)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    var = o.get("var", "dtz")
    if sys.argv[1] == "cv":
        cv(var, o.get("folds", "0,1,2").split(","))
    elif sys.argv[1] == "final":
        final(var, [int(s) for s in o.get("seeds", "23,47,71").split(",")])
    elif sys.argv[1] == "score":
        score(var)
    else:
        summary(var)
