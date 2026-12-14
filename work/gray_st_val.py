# -*- coding: utf-8 -*-
"""灰階 hotspot 分類器的自我訓練（Noisy Student 式）離線驗證（11/12）。

外框模型的第一輪自我訓練在排行榜有效（EO +0.000157、IR +0.000006）；這裡把同一個想法搬到灰階 hotspot 分類器。
transductive 留一場地（同 mv_consist_train.py）：目標 fold 不給 GT，只給「老師」= 排除該 fold 訓練的
BASE 4 模型（gbest 的 22k ×2 + Small ×2）機率平均，當軟偽標註。
損失 = BCE（其他 fold 的 GT；正樣本過採樣 8 倍 + pos_weight，同 gbest 設定）
     + λ × BCE（目標 fold 切圖，目標 = 老師機率；老師 ≥ 0.5 的切圖同樣過採樣 8 倍、同 pos_weight）。
學生 = 同架構（ConvNeXt-Tiny-22k、lr 1e-4、blur + shift 增強、12 輪），增強就是 Noisy Student 的「噪聲」。
λ = 0 的對照：mv_consist_val.json 裡同程式、同 seed 的結果（沒有就在這裡重跑）。
評估目標 fold：AP、前 R 片對中（R = GT 數）；老師本身的成績一起印出來。
用法：python gray_st_val.py folds=0,1,2 lam=0.5,1 seeds=0,1,2
"""
import os
os.environ.setdefault("HOTSPOT_AUG", "blur,shift")
import json, sys, random, time
import numpy as np
import torch
import torch.nn.functional as F
import hotspot_cls as H
import gray_val as GV
from mv_consist_train import ARCH, metrics, train_one
from mv_train_check import BASE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gray_st_val.json")


def train_st(X, y, tr, te, pt, lam, seed, epochs=12, lr=1e-4, bs=128):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = H.build_model(ARCH).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.3, weight_decay=1e-4)
    tr_idx = np.where(tr)[0]; te_idx = np.where(te)[0]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (len(tr_idx) // bs + 1))
    pos_w = torch.tensor([(y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1) / 4], device="cuda")
    w = np.where(y[tr_idx] == 1, 8.0, 1.0); w /= w.sum()
    wt = np.where(pt >= 0.5, 8.0, 1.0); wt /= wt.sum()
    hist = []
    for ep in range(epochs):
        model.train()
        order = np.random.choice(tr_idx, size=len(tr_idx), p=w)
        tot = tot_p = 0.0
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            xb = torch.from_numpy(np.stack([H.augment(X[i]) for i in idx])).cuda()
            yb = torch.from_numpy(y[idx].astype(np.float32)).cuda()
            loss = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), yb, pos_weight=pos_w)
            j = np.random.choice(len(te_idx), size=len(idx), p=wt)
            xt = torch.from_numpy(np.stack([H.augment(X[te_idx[a]]) for a in j])).cuda()
            yt = torch.from_numpy(pt[j].astype(np.float32)).cuda()
            lp = F.binary_cross_entropy_with_logits(model(xt).squeeze(1), yt, pos_weight=pos_w)
            loss = loss + lam * lp
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss.detach()) * len(idx); tot_p += float(lp.detach()) * len(idx)
        s = H.predict(model, X[te]); ap, hit = metrics(y[te], s)
        hist.append({"epoch": ep + 1, "loss": tot / len(order), "pseudo": tot_p / len(order), "target_ap": ap, "target_hits": hit})
        print("    ep %2d loss %.4f pseudo %.4f | 目標 AP %.3f 對中 %d" % (ep + 1, tot / len(order), tot_p / len(order), ap, hit), flush=True)
    s = H.predict(model, X[te])
    del model; torch.cuda.empty_cache()
    return s, hist


def main(folds, lams, seeds):
    torch.cuda.set_per_process_memory_fraction(0.6)
    X, y, ids = H.load_dataset()
    fj = json.load(open(os.path.join(HERE, "folds.json")))
    base = json.load(open(os.path.join(HERE, "mv_consist_val.json")))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for k in folds:
        te = np.isin(ids, fj[k]); tr = ~te
        pt = GV.scores(BASE, k, X, te)                 # 老師：排除 fold k 訓練的 4 模型平均（只看影像，不看 GT）
        ap, hit = metrics(y[te], pt)
        res["f%s_teacher" % k] = {"ap": ap, "hits": hit, "R": int(y[te].sum()), "pos_pseudo": int((pt >= 0.5).sum())}
        print("== fold %s 老師 AP %.3f 對中 %d/%d；偽標註 ≥0.5 共 %d 片" % (k, ap, hit, int(y[te].sum()), int((pt >= 0.5).sum())), flush=True)
        for lam in [0.0] + lams:
            for seed in seeds:
                key = "f%s_lam%g_s%d" % (k, lam, seed)
                if key in res:
                    continue
                if lam == 0 and key in base:
                    res[key] = {kk: base[key][kk] for kk in ("ap", "hits", "R")}; res[key]["from"] = "mv_consist_val.json"
                    continue
                t0 = time.time()
                print("== fold %s λ=%g seed %d" % (k, lam, seed), flush=True)
                if lam == 0:
                    s, hist = train_one(X, y, tr, te, [], 0, seed)
                else:
                    s, hist = train_st(X, y, tr, te, pt, lam, seed)
                np.save(os.path.join(HERE, "runs", "grayst_%s.npy" % key), s)
                ap, hit = metrics(y[te], s)
                res[key] = {"ap": ap, "hits": hit, "R": int(y[te].sum()), "hist": hist, "min": (time.time() - t0) / 60}
                json.dump(res, open(OUT, "w"), indent=1)
                print("   結果 AP %.3f 對中 %d/%d（%.1f 分鐘）" % (ap, hit, int(y[te].sum()), res[key]["min"]), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print("\n%-16s %s" % ("設定", "AP / 對中（各 seed）"))
    for k in folds:
        t = res["f%s_teacher" % k]
        print("fold %s 老師      AP %.3f        對中 %d/%d" % (k, t["ap"], t["hits"], t["R"]))
        for lam in [0.0] + lams:
            v = [res.get("f%s_lam%g_s%d" % (k, lam, s)) for s in seeds]
            v = [x for x in v if x]
            if v:
                print("fold %s λ=%-4g AP %.3f±%.3f  對中 %.1f±%.1f  %s" % (k, lam, np.mean([x["ap"] for x in v]), np.std([x["ap"] for x in v]),
                      np.mean([x["hits"] for x in v]), np.std([x["hits"] for x in v]), [x["hits"] for x in v]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("folds", "0,1,2").split(","), [float(x) for x in o.get("lam", "0.5,1").split(",")],
         [int(x) for x in o.get("seeds", "0,1,2").split(",")])
