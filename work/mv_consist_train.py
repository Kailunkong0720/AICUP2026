# -*- coding: utf-8 -*-
"""多視角一致性訓練（半監督，10/27）。

依據：訓練集同 group 連拍畫面對齊後，同一片實體面板的 GT 標籤跨畫面一致（2,262 對只 1 對不同）；
彩色測試面板 72% 有其他視角 → 目標域自帶「同一片面板、不同視角」的天然配對，可做一致性正則化（不需目標標籤）。

離線驗證（transductive，留一場地）：目標 fold 的影像不給標籤，只給它的多視角配對；
  損失 = BCE（其他 fold 的標註面板）+ λ × 一致性（目標配對兩個視角的預測互相當軟標籤，停止梯度）
  評估目標 fold：AP、前 R 片對中；對照 = 同程式 λ = 0。固定 12 輪（不看目標挑輪數），每輪記錄 train loss 與目標 AP（只觀察過擬合）。
模型：ConvNeXt-Tiny-22k、AdamW lr 1e-4 OneCycle、增強 blur + shift（= 灰階 gbest 的 22k 設定）。
用法：python mv_consist_train.py pairs                    建立訓練集多視角配對快取 mv_train_pairs.json
      python mv_consist_train.py val folds=0,1 lam=0,1 seeds=0,1
"""
import os
os.environ.setdefault("HOTSPOT_AUG", "blur,shift")
import json, sys, glob, csv, math, random, time
import numpy as np
import torch
import torch.nn.functional as F
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
PAIRS = os.path.join(HERE, "mv_train_pairs.json")


def build_pairs():
    import cv2
    import mv_train_check as T
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    shapes = {}
    for f in sorted(glob.glob(os.path.join(T.SRC, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        shapes[i] = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    offset, n = {}, 0
    for i in sorted(shapes):
        offset[i] = n; n += len(shapes[i])
    by_g = {}
    for i in shapes:
        by_g.setdefault(grp.get(i, "?"), []).append(i)
    sift, bf = cv2.SIFT_create(nfeatures=3000), cv2.BFMatcher(cv2.NORM_L2)
    links = []
    for g, ids in sorted(by_g.items()):
        for ia, ib, corr in T.register(sorted(ids), shapes, sift, bf):
            links += [(offset[ia] + a, offset[ib] + b) for a, b in corr]
    json.dump(links, open(PAIRS, "w"))
    print("配對 %d 組（面板索引，與 hotspot_cls.load_dataset 順序一致）" % len(links))


def metrics(y, s):
    o = np.argsort(-s, kind="stable"); R = int(y.sum())
    prec = np.cumsum(y[o]) / np.arange(1, len(o) + 1)
    return float((prec * y[o]).sum() / R), int(y[o][:R].sum())


def train_one(X, y, tr, te, pairs, lam, seed, epochs=12, lr=1e-4, bs=128):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = H.build_model(ARCH).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.3, weight_decay=1e-4)
    tr_idx = np.where(tr)[0]
    steps = epochs * (len(tr_idx) // bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    pos_w = torch.tensor([(y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1) / 4], device="cuda")
    w = np.where(y[tr_idx] == 1, 8.0, 1.0); w /= w.sum()
    P = np.array(pairs) if len(pairs) else np.zeros((0, 2), int)
    hist = []
    for ep in range(epochs):
        model.train()
        order = np.random.choice(tr_idx, size=len(tr_idx), p=w)
        tot_b = tot_c = 0.0
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            xb = torch.from_numpy(np.stack([H.augment(X[i]) for i in idx])).cuda()
            yb = torch.from_numpy(y[idx].astype(np.float32)).cuda()
            loss = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), yb, pos_weight=pos_w)
            lc = torch.zeros((), device="cuda")
            if lam > 0 and len(P):
                pp = P[np.random.randint(0, len(P), bs)]
                xa = torch.from_numpy(np.stack([H.augment(X[a]) for a in pp[:, 0]])).cuda()
                xc = torch.from_numpy(np.stack([H.augment(X[c]) for c in pp[:, 1]])).cuda()
                za, zc = model(xa).squeeze(1), model(xc).squeeze(1)
                lc = 0.5 * (F.binary_cross_entropy_with_logits(za, torch.sigmoid(zc).detach()) +
                            F.binary_cross_entropy_with_logits(zc, torch.sigmoid(za).detach()))
                loss = loss + lam * lc
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot_b += float(loss.detach()) * len(idx); tot_c += float(lc.detach()) * len(idx)
        s = H.predict(model, X[te]); ap, hit = metrics(y[te], s)
        hist.append({"epoch": ep + 1, "loss": tot_b / len(order), "cons": tot_c / len(order), "target_ap": ap, "target_hits": hit})
        print("    ep %2d loss %.4f cons %.4f | 目標 AP %.3f 對中 %d" % (ep + 1, tot_b / len(order), tot_c / len(order), ap, hit), flush=True)
    s = H.predict(model, X[te])
    del model; torch.cuda.empty_cache()
    return s, hist


def run_val(folds, lams, seeds):
    torch.cuda.set_per_process_memory_fraction(0.9)
    X, y, ids = H.load_dataset()
    fj = json.load(open(os.path.join(HERE, "folds.json")))
    links = json.load(open(PAIRS))
    out_path = os.path.join(HERE, "mv_consist_val.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for k in folds:
        te = np.isin(ids, fj[k]); tr = ~te
        tset = set(np.where(te)[0].tolist())
        pairs = [(a, b) for a, b in links if a in tset and b in tset]   # 只用目標 fold 內的配對（無標籤）
        for lam in lams:
            for seed in seeds:
                key = "f%s_lam%g_s%d" % (k, lam, seed)
                t0 = time.time()
                sv = os.path.join(HERE, "runs", "mvcval_%s.npy" % key)
                if key in res and os.path.exists(sv):
                    continue
                print("== fold %s λ=%g seed %d（目標配對 %d 組）" % (k, lam, seed, len(pairs)), flush=True)
                s, hist = train_one(X, y, tr, te, pairs, lam, seed)
                np.save(sv, s)                      # 存目標 fold 分數（之後和 gbest8 驗證版比較 / 混合）
                ap, hit = metrics(y[te], s)
                res[key] = {"ap": ap, "hits": hit, "R": int(y[te].sum()), "hist": hist, "min": (time.time() - t0) / 60}
                json.dump(res, open(out_path, "w"), indent=1)
                print("   結果 AP %.3f 對中 %d/%d（%.0f 分鐘）" % (ap, hit, int(y[te].sum()), res[key]["min"]), flush=True)
    print("\n%-14s %s" % ("設定", "AP / 對中（各 seed）"))
    for k in folds:
        for lam in lams:
            v = [res.get("f%s_lam%g_s%d" % (k, lam, s)) for s in seeds]
            v = [x for x in v if x]
            if v:
                print("fold %s λ=%-4g AP %.3f±%.3f  對中 %.1f±%.1f  %s" % (k, lam, np.mean([x["ap"] for x in v]), np.std([x["ap"] for x in v]),
                      np.mean([x["hits"] for x in v]), np.std([x["hits"] for x in v]), [x["hits"] for x in v]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "pairs":
        build_pairs()
    else:
        run_val(o.get("folds", "0,1").split(","), [float(x) for x in o.get("lam", "0,1").split(",")],
                [int(x) for x in o.get("seeds", "0,1").split(",")])
