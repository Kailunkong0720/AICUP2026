# -*- coding: utf-8 -*-
"""12/2 主線：影像 LLP-CNN —— 彩色面板裁切（不抹方框）以 sup_llp 的軟標籤訓練 ResNet18（BCE with soft targets），影像分組 5 折 OOF。
軟標籤：同 sup_llp.BATCHES（27 個排行榜批次真比例）+ 方框 .9 + KT .85 / KF .25；其餘 .03（權重 .05）。
評估：批次 OOF 平均 vs 真比例等級相關、KT vs KF（mix 分層）；輸出 work/llp_cnn_scores.json
用法：python llp_cnn.py [epochs=6]
"""
import json, os, random, sys
import numpy as np
import cv2
import torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
from pu_cnn import crop, H_, W_


def labels(d, keys, sel, by):
    import syn_eval, sq_cnn_add as A
    from fs_eval import color_hot
    from sup_llp import BATCHES
    _, _, _, _, _, KT, KF = syn_eval.known()
    M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
    ch = lambda f: color_hot(json.load(open(os.path.join(ROOT, f), encoding="utf-8")), d, sel, by)[0]
    lab, bm, cache = {}, {}, {}
    for x in KT: lab[x] = (.85, 1.0)
    for x in KF: lab[x] = (.25, .7)
    for x in M: lab[x] = (.9, 1.0)
    for nm, a, b, kind, p in BATCHES:
        for f in (a, b):
            if f not in cache: cache[f] = ch(f)
        for x in (cache[b] - cache[a] if kind == "add" else cache[a] - cache[b]):
            lab[x] = (p, 1.0); bm[x] = nm
    return lab, bm, KT, KF, M


def main(epochs=6):
    import torchvision, color_base
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    from sup_llp import BATCHES
    d, keys, sel, by = color_base.load()
    lab, bm, KT, KF, M = labels(d, keys, sel, by)
    X = np.zeros((len(keys), H_, W_, 3), np.uint8); idx = {x: n for n, x in enumerate(keys)}
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
        for j in by[k]:
            X[idx[(k, j)]] = crop(img, sel[k][j]["points"])
    p = np.array([lab[x][0] if x in lab else .03 for x in keys], np.float32); w = np.array([lab[x][1] if x in lab else .05 for x in keys], np.float32)
    img_of = np.array([k for k, j in keys]); uimg = sorted(set(img_of)); random.Random(1).shuffle(uimg); fold = {k: n % 5 for n, k in enumerate(uimg)}
    T = lambda a: (torch.tensor(np.ascontiguousarray(a), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - 0.45) / 0.25
    lab_idx = [n for n, x in enumerate(keys) if x in lab]; unl = [n for n, x in enumerate(keys) if x not in lab]
    oof = np.zeros(len(keys)); rng = random.Random(0)
    for f in range(5):
        trL = [n for n in lab_idx if fold[img_of[n]] != f]; trU = [n for n in unl if fold[img_of[n]] != f]; va = [n for n in range(len(keys)) if fold[img_of[n]] == f]
        net = torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc = nn.Linear(512, 1); net = net.cuda()
        steps = epochs * 80; opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps)
        net.train()
        for st in range(steps):
            b = rng.sample(trL, min(64, len(trL))) + rng.sample(trU, 64)
            xb = X[b]
            if rng.random() < .5: xb = xb[:, :, ::-1]
            if rng.random() < .5: xb = xb[:, ::-1]
            x = T(xb).cuda(); y = torch.tensor(p[b]).cuda(); ww = torch.tensor(w[b]).cuda()
            loss = (F.binary_cross_entropy_with_logits(net(x).view(-1), y, reduction="none") * ww).sum() / ww.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            for a in range(0, len(va), 512):
                ii = va[a:a + 512]; xb = X[ii]
                s = (torch.sigmoid(net(T(xb).cuda())).view(-1) + torch.sigmoid(net(T(xb[:, :, ::-1]).cuda())).view(-1)) / 2
                oof[ii] = s.cpu().numpy()
        print("fold %d done" % f, flush=True)
    bmeans = [(pp, np.mean([oof[idx[x]] for x in bm if bm[x] == nm])) for nm, a, b, kind, pp in BATCHES if any(v == nm for v in bm.values())]
    print("批次 OOF 平均 vs 真比例 等級相關 %.3f" % spearmanr([t[0] for t in bmeans], [t[1] for t in bmeans]).correlation)
    kk = np.array([(x in KT or x in KF) and x not in M for x in keys]); yk = np.array([1 if x in KT else 0 for x in keys])
    print("KT vs KF AUC %.3f" % roc_auc_score(yk[kk], oof[kk]))
    for nm, a, b, kind, pp in BATCHES:
        v = [oof[idx[x]] for x in bm if bm[x] == nm]
        if v: print("  %-10s 真 %.2f  CNN 平均 %.3f" % (nm, pp, np.mean(v)))
    out = {}
    for (k, j), v in zip(keys, oof):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    json.dump(out, open(os.path.join(HERE, "llp_cnn_scores.json"), "w")); print("→ work/llp_cnn_scores.json")


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("epochs", 6)))
