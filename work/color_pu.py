# -*- coding: utf-8 -*-
"""想法 A：彩色域 hotspot 分類器（11/5，交叉配適版）。
既有分類器都是灰階訓練再轉到彩色；共識分類器雖用彩色偽標籤，但在自己的訓練面板上預測（會背答案，train loss 0.001）。
這裡直接用彩色切圖訓練，且做**按場景分組的交叉配適**：同一場景（mv_pairs_color 連通的影像）的面板只由沒看過該場景的模型評分，
所以每片面板的分數不含它自己的標籤（confident learning）→ 真正可檢驗「偽標籤規律」能否找出標錯的面板。
軟標籤：依主版本 mix 名次 → 機率（前 300 .85、前 600 .70、前 900 .45、前 1400 .20、前 3000 .05、其餘 .01）；
       目前選中但名次 > 900 的至少 .45；lb=1 時再用排行榜反推的已知真 .45 / 已知假 .10 覆蓋。
輸入：原始偽彩色切圖 96×144，外擴 30%（看得到鄰片）。ConvNeXt-Tiny-22k、lr 1e-4、clip 1.0、BCE。
用法：
  python color_pu.py train tag=v0 lb=0 seed=0 [ep=12] [folds=5]  → work/side_color_pu_<tag>_s<seed>.json、runs/color_pu_<tag>_s<seed>.log
  python color_pu.py eval tags=v0,v2                               → 已知面板的邊界區 AUC 與換片篩選（和隨機比較）
"""
import os, sys, json, time, collections
import numpy as np
import cv2
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def base_info():
    import screen
    import fs_eval as FE
    C = screen._load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    by = collections.defaultdict(list)
    for k, j in keys:
        by[k].append(j)
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_quadENS3.json"), encoding="utf-8"))
    cur, kj2obj = FE.color_hot(S, d, sel, by)
    cur0, _ = FE.color_hot(json.load(open(FE.BASE, encoding="utf-8")), d, sel, by)
    groups = {"lf/lt": (set(C["lf"]), set(C["lt"]))}
    for name, path in FE.CODEX.items():
        X, _ = FE.color_hot(json.load(open(path, encoding="utf-8")), d, sel, by)
        groups[name] = (X - cur0, cur0 - X)          # (已知假, 已知真)
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    order = np.argsort(-mix, kind="stable"); mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    return dict(d=d, keys=keys, by=by, cur=cur, kj2obj=kj2obj, groups=groups, mix=mix, mrank=mrank, S=S, sel=sel)


def soft_labels(I, lb):
    keys, mrank, cur = I["keys"], I["mrank"], I["cur"]
    bins = [(300, .85), (600, .70), (900, .45), (1400, .20), (3000, .05), (10 ** 9, .01)]
    y = np.array([next(v for r, v in bins if mrank[n] <= r) for n in range(len(keys))], np.float32)
    for n, kj in enumerate(keys):
        if kj in cur:
            y[n] = max(y[n], .45)
    if lb:
        kf = set().union(*[f for f, _ in I["groups"].values()]); kt = set().union(*[t for _, t in I["groups"].values()])
        for n, kj in enumerate(keys):
            if kj in kf and kj not in kt:
                y[n] = .10
            elif kj in kt and kj not in kf:
                y[n] = .45
    return y


def scene_folds(I, nf):
    """mv_pairs_color 連通的影像視為同一場景，整個場景放在同一折（依面板數平衡）。"""
    imgs = sorted(I["by"])
    parent = {k: k for k in imgs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for p in json.load(open(os.path.join(HERE, "mv_pairs_color.json"))):
        a, b = p["a"], p["b"]
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    comp = collections.defaultdict(list)
    for k in imgs:
        comp[find(k)].append(k)
    fold = {}; load = [0] * nf
    for c in sorted(comp.values(), key=lambda v: -sum(len(I["by"][k]) for k in v)):
        f = int(np.argmin(load))
        for k in c:
            fold[k] = f
        load[f] += sum(len(I["by"][k]) for k in c)
    print("場景 %d 個（最大 %d 張影像）；各折面板數 %s" % (len(comp), max(len(v) for v in comp.values()), load), flush=True)
    return fold


def crops_of(I):
    import hotspot_cls as H
    H.set_crop(96, 144); H.set_margin(0.3)
    X = np.zeros((len(I["keys"]), 144, 96, 3), np.uint8)
    idx = collections.defaultdict(list)
    for n, (k, j) in enumerate(I["keys"]):
        idx[k].append((n, j))
    for k, v in idx.items():
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        for n, j in v:
            X[n] = H.warp_panel(img, I["d"][k][j]["points"])
    return X


def aug(x, rng):
    if rng.random() < .5:
        x = x[:, ::-1]
    if rng.random() < .5:
        x = x[::-1]
    dx, dy = rng.integers(-6, 7), rng.integers(-8, 9)
    return np.roll(np.roll(x, dx, 1), dy, 0)


def tensor(X):
    x = (X[..., ::-1].astype(np.float32) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).cuda()


def train(tag, lb, seed, ep, nf, bs=96, lr=1e-4):
    import hotspot_cls as H
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    torch.cuda.set_per_process_memory_fraction(0.9)
    I = base_info(); y = soft_labels(I, lb); keys = I["keys"]
    t0 = time.time(); X = crops_of(I); print("切圖 %s，%.0f s；軟標籤總和 %.0f" % (X.shape, time.time() - t0, y.sum()), flush=True)
    fold = scene_folds(I, nf); fa = np.array([fold[k] for k, _ in keys])
    known = {kj: 1 for _, t in I["groups"].values() for kj in t}; known0 = {kj: 0 for f, _ in I["groups"].values() for kj in f}
    oof = np.zeros(len(keys), np.float32)
    log = open(os.path.join(HERE, "runs", "color_pu_%s_s%d.log" % (tag, seed)), "w", encoding="utf-8")
    for f in range(nf):
        tr, va = np.where(fa != f)[0], np.where(fa == f)[0]
        pos = tr[y[tr] >= .2]; neg = tr[y[tr] < .2]
        net = H.build_model("timm:convnext_tiny.fb_in22k_ft_in1k").cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
        n_ep_items = len(pos) + min(len(neg), 3 * len(pos))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=ep * (n_ep_items // bs), pct_start=0.1)
        for e in range(ep):
            net.train(); samp = np.r_[pos, rng.choice(neg, min(len(neg), 3 * len(pos)), replace=False)]; rng.shuffle(samp); tl = []; t1 = time.time()
            for b in range(len(samp) // bs):
                ii = samp[b * bs:(b + 1) * bs]
                xb = tensor(np.stack([aug(X[i], rng) for i in ii])); yb = torch.from_numpy(y[ii]).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logit = net(xb).squeeze(1).float()
                    loss = F.binary_cross_entropy_with_logits(logit, yb)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); sched.step(); tl.append(loss.item())
            net.eval(); ps = []
            with torch.no_grad():
                for b in range(0, len(va), 512):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        ps.append(torch.sigmoid(net(tensor(X[va[b:b + 512]])).squeeze(1).float()).cpu().numpy())
            p = np.concatenate(ps)
            pc = np.clip(p, 1e-5, 1 - 1e-5)
            vbce = float(-(y[va] * np.log(pc) + (1 - y[va]) * np.log(1 - pc)).mean())
            rec = {"fold": f, "ep": e + 1, "train_bce": round(float(np.mean(tl)), 4), "val_bce": round(vbce, 4),
                   "val_corr_mix": round(float(np.corrcoef(p, I["mix"][va])[0, 1]), 3), "sec": round(time.time() - t1)}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        oof[va] = p
        del net, opt; torch.cuda.empty_cache()
    out = os.path.join(HERE, "side_color_pu_%s_s%d.json" % (tag, seed))
    json.dump({"%s|%d" % kj: round(float(v), 5) for kj, v in zip(keys, oof)}, open(out, "w", encoding="utf-8"))
    print("→", out)


def rank01(v):
    r = np.empty(len(v), float); r[np.argsort(v, kind="stable")] = np.arange(len(v)); return r / max(len(v) - 1, 1)


def load_score(keys, tag):
    import glob
    fs = sorted(glob.glob(os.path.join(HERE, "side_color_pu_%s_s*.json" % tag)))
    vals = []
    for f in fs:
        v = json.load(open(f, encoding="utf-8"))
        vals.append(rank01(np.array([v["%s|%d" % kj] for kj in keys])))
    return np.mean(vals, 0), len(fs)


def swap_screen(I, s, K=30, margin=.05):
    keys, cur, mrank, kj2obj, d = I["keys"], I["cur"], I["mrank"], I["kj2obj"], I["d"]
    idx = {kj: n for n, kj in enumerate(keys)}; r = rank01(s)
    out_c = sorted([kj for kj in cur if mrank[idx[kj]] > 790], key=lambda kj: r[idx[kj]])
    in_c = sorted([kj for kj in kj2obj if kj not in cur and mrank[idx[kj]] <= 1400 and d[kj[0]][kj[1]]["conf"] >= .65], key=lambda kj: -r[idx[kj]])
    sw = []
    for a, b in zip(out_c, in_c):
        if len(sw) >= K or r[idx[b]] - r[idx[a]] <= margin:
            break
        sw.append((a, b))
    return sw


def evaluate(tags):
    from hotspot_cls import auc
    I = base_info(); keys, mrank, d = I["keys"], I["mrank"], I["d"]
    idx = {kj: n for n, kj in enumerate(keys)}
    kf = set().union(*[f for f, _ in I["groups"].values()]); kt = set().union(*[t for _, t in I["groups"].values()])
    fields = {}
    for t in tags:
        fields[t], n = load_score(keys, t); print("%s：%d 個 seed" % (t, n))
    for f in ("q38_avg3", "an_knn", "hot_cc", "hot_pdg"):
        fields[f] = np.array([d[k][j][f] for k, j in keys], float)
    fields["mix"] = I["mix"]
    fields["random"] = np.random.RandomState(0).rand(len(keys))
    band = [(600, 1400), (790, 1400)]
    print("\n已知面板 AUC（已知真 vs 已知假；只算主版本名次在區間內，排除選片狀態的直接影響較多）：")
    print("%-10s %s" % ("", "  ".join("%-16s" % ("%d-%d" % b) for b in band) + "  ".join("%-14s" % g for g in I["groups"])))
    for f, v in fields.items():
        row = []
        for lo, hi in band:
            ii = [idx[x] for x in (kf ^ kt) if x in idx and lo <= mrank[idx[x]] <= hi]
            y = np.array([keys[i] in kt for i in ii], int)
            row.append("%.3f(%d/%d)" % (auc(y, v[ii]), y.sum(), len(y) - y.sum()))
        for g, (F_, T_) in I["groups"].items():
            ii = [idx[x] for x in (F_ ^ T_) if x in idx and 600 <= mrank[idx[x]] <= 1400]
            y = np.array([keys[i] in T_ for i in ii], int)
            row.append("%.3f" % auc(y, v[ii]) if 0 < y.sum() < len(y) else "-")
        print("%-10s %s" % (f, "  ".join("%-16s" % x for x in row[:2]) + "  ".join("%-14s" % x for x in row[2:])))
    print("\n換片篩選（保護前 790、池 1,400、K=30、margin .05）：換進已知假 / 換進已知真；換出已知真 / 換出已知假")
    rnd = []
    for sd in range(20):
        sw = swap_screen(I, np.random.RandomState(sd).rand(len(keys)))
        ins, outs = {b for _, b in sw}, {a for a, _ in sw}
        rnd.append((len(sw), len(ins & kf), len(ins & kt), len(outs & kt), len(outs & kf)))
    print("%-10s 換 %4.1f 對：進假 %4.1f 進真 %4.1f；出真 %4.1f 出假 %4.1f" % (("random×20",) + tuple(np.mean(rnd, 0))))
    for f, v in fields.items():
        if f in ("mix", "random"):
            continue
        sw = swap_screen(I, v)
        ins, outs = {b for _, b in sw}, {a for a, _ in sw}
        net = .1 * len(ins & kf) + .45 * len(ins & kt) - .45 * len(outs & kt) - .1 * len(outs & kf)
        print("%-10s 換 %4d 對：進假 %4d 進真 %4d；出真 %4d 出假 %4d｜已知部分淨 TP %+.1f（其他 %d 片未知）" % (
            f, len(sw), len(ins & kf), len(ins & kt), len(outs & kt), len(outs & kf), net,
            2 * len(sw) - len(ins & (kf | kt)) - len(outs & (kf | kt))))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "train":
        train(o["tag"], o.get("lb", "0") == "1", int(o.get("seed", 0)), int(o.get("ep", 12)), int(o.get("folds", 5)))
    else:
        evaluate(o["tags"].split(","))
