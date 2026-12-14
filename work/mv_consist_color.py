# -*- coding: utf-8 -*-
"""多視角一致性訓練 → 彩色測試面板分數 hot_mvc（10/27）。

離線驗證（mv_consist_train.py，目標場地不給標籤、只給它的多視角配對，3 seed）：
  G02 前 190 片對中 178.7 → 187.3、AP 0.988 → 0.997；G04 195.0 → 207.0、AP 0.870 → 0.949；所有 seed 都進步、後段無過擬合。
這裡用完全相同的設定（ConvNeXt-Tiny-22k、lr 1e-4、blur+shift、λ = 1、12 輪、seed 0/1/2）：
  標註 = 全部訓練面板；一致性配對 = 彩色測試圖之間的跨畫面對應（mv_pairs_color.json，經外框配對到 preds 的彩色面板）
輸出：runs/mvc_color_s{seed}.pt、side_hot_mvc.json（3 seed 平均，所有彩色面板）
用法：python mv_consist_color.py [seeds=0,1,2]
"""
import os
os.environ.setdefault("HOTSPOT_AUG", "blur,shift")
import json, sys
import numpy as np
import torch
import hotspot_cls as H
from mv_consist_train import train_one

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def color_crops_and_pairs():
    from p790_quota import match
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_col0.5t_gadq.json"), encoding="utf-8"))
    pairs = json.load(open(os.path.join(HERE, "mv_pairs_color.json")))
    keys = [(k, j) for k in sorted(d) for j, o in enumerate(d[k]) if o.get("color")]
    pos = {kj: n for n, kj in enumerate(keys)}
    X = []
    for k in sorted({k for k, _ in keys}):
        v = d[k]
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [o["points"] for o in v if o.get("color")])
        for j, o in enumerate(v):
            if o.get("color"):
                X.append(H.make_input(gray, o["points"], med, std))
    X = np.stack(X)
    obj2kj = {}
    for k in {k for k, _ in keys}:
        js = [j for j, o in enumerate(d[k]) if o.get("color")]
        ix = [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot")]
        for a, b in match([S[k][i] for i in ix], [sel[k][j]["points"] for j in js]).items():
            obj2kj[(k, ix[a])] = (k, js[b])
    P = []
    for p in pairs:
        for i, j in p["corr"]:
            a, b = obj2kj.get((p["a"], i)), obj2kj.get((p["b"], j))
            if a and b:
                P.append((pos[a], pos[b]))
    return keys, X, P


def main(seeds):
    torch.cuda.set_per_process_memory_fraction(0.9)
    H.set_crop(64, 96); H.set_margin(0)
    Xt, yt, _ = H.load_dataset()
    keys, Xc, P = color_crops_and_pairs()
    print("訓練面板 %d（hotspot %d）；彩色測試面板 %d；彩色多視角配對 %d 組" % (len(yt), int(yt.sum()), len(Xc), len(P)), flush=True)
    X = np.concatenate([Xt, Xc.astype(Xt.dtype)]); y = np.concatenate([yt, np.zeros(len(Xc), yt.dtype)])
    tr = np.r_[np.ones(len(yt), bool), np.zeros(len(Xc), bool)]
    pairs = [(len(yt) + a, len(yt) + b) for a, b in P]
    te = np.where(~tr)[0][:2000]           # 只為了讓 train_one 每輪跑得動（無標籤，數值無意義）
    scores = []
    for s in seeds:
        path = os.path.join(HERE, "runs", "mvc_color_s%d.pt" % s)
        sc_path = path.replace(".pt", "_scores.npy")
        if os.path.exists(sc_path):
            scores.append(np.load(sc_path)); continue
        print("== seed %d" % s, flush=True)
        model_scores, hist = train_one_full(X, y, tr, pairs, s)
        np.save(sc_path, model_scores)
        json.dump(hist, open(path.replace(".pt", "_hist.json"), "w"), indent=1)
        scores.append(model_scores)
    p = np.mean(scores, 0)
    json.dump({"field": "hot_mvc", "values": [[k, j, round(float(v), 6)] for (k, j), v in zip(keys, p)]},
              open(os.path.join(HERE, "side_hot_mvc.json"), "w", encoding="utf-8"))
    print("wrote side_hot_mvc.json（%d seed 平均，%d 片）；seed 間相關 %s" % (
        len(scores), len(p), np.round(np.corrcoef(np.stack(scores)), 3).tolist() if len(scores) > 1 else "-"))


def train_one_full(X, y, tr, pairs, seed, save_name="mvc_color_s%d"):
    """同 mv_consist_train.train_one 的訓練（不做每輪評估），訓練完對所有彩色面板評分並存權重。"""
    import random
    import torch.nn.functional as F
    from mv_consist_train import ARCH
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = H.build_model(ARCH).cuda()
    lr, bs, epochs = 1e-4, 128, 12
    opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.3, weight_decay=1e-4)
    tr_idx = np.where(tr)[0]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (len(tr_idx) // bs + 1))
    pos_w = torch.tensor([(y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1) / 4], device="cuda")
    w = np.where(y[tr_idx] == 1, 8.0, 1.0); w /= w.sum()
    P = np.array(pairs)
    hist = []
    for ep in range(epochs):
        model.train()
        order = np.random.choice(tr_idx, size=len(tr_idx), p=w)
        tb = tc = 0.0
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            xb = torch.from_numpy(np.stack([H.augment(X[i]) for i in idx])).cuda()
            yb = torch.from_numpy(y[idx].astype(np.float32)).cuda()
            loss = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), yb, pos_weight=pos_w)
            pp = P[np.random.randint(0, len(P), bs)]
            xa = torch.from_numpy(np.stack([H.augment(X[a]) for a in pp[:, 0]])).cuda()
            xc = torch.from_numpy(np.stack([H.augment(X[c]) for c in pp[:, 1]])).cuda()
            za, zc = model(xa).squeeze(1), model(xc).squeeze(1)
            lc = 0.5 * (F.binary_cross_entropy_with_logits(za, torch.sigmoid(zc).detach()) +
                        F.binary_cross_entropy_with_logits(zc, torch.sigmoid(za).detach()))
            loss = loss + 1.0 * lc
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tb += float(loss.detach()) * len(idx); tc += float(lc.detach()) * len(idx)
        hist.append({"epoch": ep + 1, "loss": tb / len(order), "cons": tc / len(order)})
        print("    ep %2d loss %.4f cons %.4f" % (ep + 1, tb / len(order), tc / len(order)), flush=True)
    torch.save(model.state_dict(), os.path.join(HERE, "runs", (save_name % seed) + ".pt"))
    s = H.predict(model, X[~tr])
    del model; torch.cuda.empty_cache()
    return s, hist


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main([int(x) for x in o.get("seeds", "0,1,2").split(",")])
