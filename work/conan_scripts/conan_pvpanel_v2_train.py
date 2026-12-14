# -*- coding: utf-8 -*-
"""conan-gpu 11/28（遠端 CONAN）：pvpanel v2 —— PV-HSD 多色盤一致性訓練（arXiv 2512.06504 的想法，palette-DG 的成對視角做法）。
三個視角（同一片面板、同一個標籤）：iron = DJI ironbow 預覽、pal = 輻射 T 以面板為主拉伸後畫成我們測試圖的色盤再 normalize_ir、white = 白熱。
每個 batch 每片面板隨機取兩個不同視角：loss = ½(BCE_a + BCE_b) + 0.08 × smooth_L1(σ_a, σ_b)（同 train_pdg.py）；其餘同 conan_pvpanel_train.py。
資料先轉成 .npy 用 mmap 讀（3 個 seed 同時跑時共用一份頁快取，不會超過容器 40 GB）。
驗證：PV-HSD 留出群組（pal 視角為主、iron 參考）、AICUP 上色視角三組場地。選輪 = PV 留出 pal AP。
用法：python conan_pvpanel_v2_train.py prep                      # npz → npy（一次）
      python conan_pvpanel_v2_train.py split [epochs=9] [seed=0]
輸出 results/conan_pvpanel_v2_split_s<seed>_scores.json、results/pvpanel_v2_split_s<seed>_hist.json
"""
import json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import conan_pvpanel_train as T

CONS_W = 0.08
NPY = os.path.join(T.DATA, "npy")


def prep():
    os.makedirs(NPY, exist_ok=True)
    z = np.load(os.path.join(T.DATA, "conan_pv_crops.npz"))
    np.save(os.path.join(NPY, "iron.npy"), z["X"]); np.save(os.path.join(NPY, "y.npy"), z["y"]); np.save(os.path.join(NPY, "val.npy"), z["val"])
    v = np.load(os.path.join(T.DATA, "conan_pv_crops_v2.npz"))
    np.save(os.path.join(NPY, "pal.npy"), v["Xpal"]); np.save(os.path.join(NPY, "white.npy"), v["Xwhite"])
    print("prep ok", {k: np.load(os.path.join(NPY, k + ".npy"), mmap_mode="r").shape for k in ("iron", "pal", "white", "y")}, flush=True)


def main(epochs, seed):
    import timm
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    V = [np.load(os.path.join(NPY, k + ".npy"), mmap_mode="r") for k in ("iron", "pal", "white")]
    y = np.load(os.path.join(NPY, "y.npy")).astype(int); val = np.load(os.path.join(NPY, "val.npy"))
    e = np.load(os.path.join(T.DATA, "conan_aicup_eval.npz")); Xc, yc, gf, Xt, tkeys = e["Xc"], e["y"].astype(int), e["gfold"], e["Xt"], e["tkeys"]
    tr = np.where(~val)[0]; va = np.where(val)[0]
    print("v2 split：PV 訓練 %d（hotspot %d）、留出 %d（hotspot %d）；三視角 iron / pal / white" % (len(tr), y[tr].sum(), len(va), y[va].sum()), flush=True)
    model = timm.create_model(T.ARCH, pretrained=True, num_classes=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=T.LR * 0.3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=T.LR, total_steps=epochs * math.ceil(len(tr) / T.BATCH))
    yt = y[tr]; wts = np.where(yt == 1, 8.0, 1.0); wts /= wts.sum()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(yt == 0).sum() / (yt == 1).sum() / 4.0], device="cuda"))
    hist = []; best = None
    Vva = [np.asarray(v[va]) for v in V[:2]]                      # 留出：iron、pal
    for ep in range(epochs):
        model.train(); chosen = np.sort(np.random.choice(tr, size=len(tr), p=wts)); np.random.shuffle(chosen); tot = 0.0; t0 = time.time()
        for b in range(0, len(chosen), T.BATCH):
            ix = chosen[b:b + T.BATCH]
            pa = [random.sample((0, 1, 2), 2) for _ in ix]
            xa = np.stack([T.augment_view(np.array(V[p[0]][i], np.float32)) for i, p in zip(ix, pa)])
            xb = np.stack([T.augment_view(np.array(V[p[1]][i], np.float32)) for i, p in zip(ix, pa)])
            x = torch.from_numpy(np.concatenate([xa, xb])).cuda(); yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lo = model(x).squeeze(1).float()
            la, lb = lo[:len(ix)], lo[len(ix):]
            loss = 0.5 * (lossf(la, yb) + lossf(lb, yb)) + CONS_W * F.smooth_l1_loss(torch.sigmoid(la), torch.sigmoid(lb))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tot += float(loss.detach()) * len(ix)
        r = {"epoch": ep + 1, "loss": tot / len(chosen), "sec": time.time() - t0}
        pi, pp = T.predict(model, Vva[0]), T.predict(model, Vva[1])
        r["pv_iron"] = (T.auc(y[va], pi), T.ap(y[va], pi)); r["pv_pal"] = (T.auc(y[va], pp), T.ap(y[va], pp))
        pc = T.predict(model, Xc); r["aicup_all"] = (T.auc(yc, pc), T.ap(yc, pc))
        for f in (0, 1, 2):
            m = gf == f; r["aicup_f%d" % f] = (T.auc(yc[m], pc[m]), T.ap(yc[m], pc[m]))
        print("第 %d 輪 loss %.4f（%.0f s）｜PV 留出 pal %.3f/%.3f、iron %.3f/%.3f｜AICUP 上色 全 %.3f/%.3f、f0 %.3f/%.3f、f1 %.3f/%.3f、f2 %.3f/%.3f" % (
            ep + 1, r["loss"], r["sec"], *r["pv_pal"], *r["pv_iron"], *r["aicup_all"], *r["aicup_f0"], *r["aicup_f1"], *r["aicup_f2"]), flush=True)
        hist.append(r)
        if best is None or r["pv_pal"][1] > best[0]:
            best = (r["pv_pal"][1], ep + 1, T.predict(model, Xt), pc)
    tag = "split_s%d" % seed
    json.dump(hist, open(os.path.join(T.RES, "pvpanel_v2_%s_hist.json" % tag), "w"), indent=1)
    np.save(os.path.join(T.RES, "pvpanel_v2_%s_xc.npy" % tag), best[3])
    T.to_json(tkeys, best[2], os.path.join(T.RES, "conan_pvpanel_v2_%s_scores.json" % tag))
    print("最佳輪（PV 留出 pal AP）：第 %d 輪 %.3f → results/conan_pvpanel_v2_%s_scores.json" % (best[1], best[0], tag), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    else:
        o = dict(a.split("=", 1) for a in sys.argv[2:])
        main(int(o.get("epochs", 9)), int(o.get("seed", 0)))
