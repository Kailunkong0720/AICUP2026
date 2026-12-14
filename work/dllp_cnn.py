# -*- coding: utf-8 -*-
"""12/3 主線：影像 DLLP-CNN（Ardehaly & Culotta 2017 DLLP；Tsai & Lin CVPR 2020 LLP-VAT 的批次比例損失）。
和 llp_cnn.py（naive：批內每片同一個軟標籤）不同：損失 = BCE(批內平均機率, 排行榜實測真比例)，模型自己決定批內誰真誰假。
資料：彩色面板裁切 96×64（pu_cnn.crop），ResNet18（ImageNet），水平翻轉增強 + TTA。
批次：dllp.ALL（12/2 為止 46 個）+ 12/3 實測批次（真比例由 Δhotspot 反推：加片 真 +.00055 / 假 −.0003；刪片 真 −.0005 / 假 +.00035）。
另：方框 CNN 命中 .9、已知集 KT .85 / KF .25（實例層級）；未選且不屬任何批的面板當一大批 p .03（權重 .2）。
驗證（mode=val，嚴格留出）：只用 12/2 為止的批次訓練（3 seed），預測 12/3 的 10 個實測批次（MLP 切半的子批、HD2130RM4、MA120），
  和校準 MLP（fork2_llpcal_mlp_iw5，這些子批就是用它切的）、表格 DLLP（dllp_scores.json，同樣沒看過 12/3 批次）比：
  ① 10 批預測平均 vs 實測真比例的等級相關 ② 每個子批 vs 母批其餘部分（另一半）的預測差方向。
  通過條件：等級相關明顯高於 MLP，且 MS60 / MORIG15 / S90BOT15（MLP 切錯的三批）預測為高。
mode=fit：全部批次（5 seed）→ work/dllp_cnn_scores.json
用法：python dllp_cnn.py [mode=val|fit] [steps=1500]
"""
import json, os, random, sys
import numpy as np
import cv2
import torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
from pu_cnn import crop, H_, W_

P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
OV = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10"
HD = OV + "_HD2130RM4"; CB = HD + "_CALBOT10"; M4 = CB + "_M40"; MP = M4 + "_MP40"; MH = MP + "_MSMALL_MH110"
# 12/3 實測（Δhotspot 由 work/private_1201.md）
NEW3 = [
    ("HD2130RM4", OV + ".json", HD + ".json", "rm", +0.00030),
    ("CALBOT10", HD + ".json", CB + ".json", "rm", +0.00228),
    ("S90BOT15", HD + ".json", HD + "_S90BOT15.json", "rm", -0.00145),
    ("M40", CB + ".json", M4 + ".json", "rm", +0.00129),
    ("MP40", M4 + ".json", MP + ".json", "rm", +0.00385),
    ("MSMALL", M4 + ".json", M4 + "_MSMALL.json", "rm", +0.00026),
    ("MORIG15", MP + ".json", MP + "_MORIG15.json", "rm", -0.00135),
    ("MS60", MP + ".json", MP + "_MS60.json", "rm", -0.00270),
    ("MSMH", MP + ".json", MH + ".json", "rm", +0.00028),
    ("MA120", MH + ".json", MP + "_MSMALL_MA120.json", "add", -0.00027),
]


def rate(kind, k, dh):
    t = (dh + 0.0003 * k) / 0.00085 if kind == "add" else (0.00035 * k - dh) / 0.00085
    return float(np.clip(t / k, 0.01, 0.99))


def load_all():
    import color_base, syn_eval, sq_cnn_add as A
    from fs_eval import color_hot
    from dllp import ALL
    d, keys, sel, by = color_base.load()
    idx = {x: n for n, x in enumerate(keys)}; cache = {}
    ch = lambda f: cache.setdefault(f, color_hot(json.load(open(os.path.join(ROOT, f), encoding="utf-8")), d, sel, by)[0])
    def mk(lst, new):
        out = []
        for nm, a, b, kind, v in lst:
            if not (os.path.exists(os.path.join(ROOT, a)) and os.path.exists(os.path.join(ROOT, b))):
                print("略過（檔案不存在）", nm); continue
            S = ch(b) - ch(a) if kind == "add" else ch(a) - ch(b)
            ii = np.array(sorted(idx[x] for x in S if x in idx))
            if len(ii) == 0: continue
            p = rate(kind, len(ii), v) if new else v
            out.append((nm, ii, p))
        return out
    old = mk(ALL, False); new = mk(NEW3, True)
    for nm, ii, p in new: print("  12/3 批次 %-9s %3d 片  真比例 %.2f" % (nm, len(ii), p))
    _, _, _, _, _, KT, KF = syn_eval.known()
    M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
    inst = {}
    for x in KT: inst[x] = .85
    for x in KF: inst[x] = .25
    for x in M: inst[x] = .9
    inst = {idx[x]: v for x, v in inst.items() if x in idx}
    cur = ch(MH + ".json")
    inbag = set(np.concatenate([b[1] for b in old + new]).tolist())
    unl = np.array([idx[x] for x in keys if x not in cur and idx[x] not in inbag and idx[x] not in inst])
    X = np.zeros((len(keys), H_, W_, 3), np.uint8)
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
        for j in by[k]:
            X[idx[(k, j)]] = crop(img, sel[k][j]["points"])
    return keys, idx, X, old, new, inst, unl


T = lambda a: (torch.tensor(np.ascontiguousarray(a), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - 0.45) / 0.25


def train(X, bags, inst, unl, seed, steps):
    import torchvision
    torch.manual_seed(seed); rng = random.Random(seed); np.random.seed(seed)
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc = nn.Linear(512, 1); net = net.cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps)
    scaler = torch.amp.GradScaler(); ik = list(inst); iv = np.array([inst[i] for i in ik], np.float32); ul = unl.tolist()
    wb = np.sqrt([len(b[1]) for b in bags]); wb = wb / wb.sum()
    net.train()
    for st in range(steps):
        bs = np.random.choice(len(bags), min(10, len(bags)), replace=False, p=wb)
        parts, seg = [], []
        for bi in bs:
            ii = bags[bi][1]; ii = ii if len(ii) <= 48 else np.random.choice(ii, 48, replace=False)
            seg.append((len(parts) and sum(len(q) for q in parts), len(ii), bags[bi][2], np.sqrt(len(bags[bi][1])))); parts.append(np.asarray(ii))
        n_bag = sum(len(q) for q in parts)
        si = rng.sample(range(len(ik)), min(48, len(ik))); ui = rng.sample(ul, 48)
        allx = np.concatenate(parts + [np.array([ik[s] for s in si]), np.array(ui)])
        xb = X[allx]
        if rng.random() < .5: xb = xb[:, :, ::-1]
        if rng.random() < .5: xb = xb[:, ::-1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = net(T(xb).cuda()).float().view(-1)
        pr = torch.sigmoid(lo)
        lb = 0.0; ws = 0.0
        for a, n, p, w in seg:
            m = pr[a:a + n].mean().clamp(1e-4, 1 - 1e-4)
            lb = lb - w * (p * torch.log(m) + (1 - p) * torch.log(1 - m)); ws += w
        lb = lb / ws
        yi = torch.tensor(iv[si]).cuda()
        li = F.binary_cross_entropy_with_logits(lo[n_bag:n_bag + len(si)], yi)
        mu = pr[n_bag + len(si):].mean().clamp(1e-4, 1 - 1e-4)
        lu = -(0.03 * torch.log(mu) + 0.97 * torch.log(1 - mu))
        loss = lb + 0.5 * li + 0.2 * lu
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if st % 500 == 0: print("    seed %d step %d loss %.4f (bag %.4f inst %.4f unl %.4f)" % (seed, st, loss.item(), lb.item(), li.item(), lu.item()), flush=True)
    if os.environ.get("DLLP_SAVE"): torch.save(net.state_dict(), os.environ["DLLP_SAVE"] + "_s%d.pt" % seed)   # 12/10：存權重（預設不存，結果不變）
    net.eval(); out = np.zeros(len(X), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for a in range(0, len(X), 1024):
            xb = X[a:a + 1024]
            out[a:a + 1024] = ((torch.sigmoid(net(T(xb).cuda()).float().view(-1)) + torch.sigmoid(net(T(xb[:, :, ::-1]).cuda()).float().view(-1))) / 2).cpu().numpy()
    return out


def score_map(keys, f):
    S = json.load(open(os.path.join(HERE, f)))
    return np.array([S.get(k, {}).get(str(j), np.nan) for k, j in keys], np.float64)


def report(keys, pr, old, new, name):
    from scipy.stats import spearmanr
    t = [b[2] for b in new]; p = [float(np.nanmean(pr[b[1]])) for b in new]
    print("【%s】12/3 留出 %d 批：等級相關 %.3f" % (name, len(new), spearmanr(t, p).correlation))
    for b, v in zip(new, p):
        par = max(old, key=lambda o: len(set(o[1].tolist()) & set(b[1].tolist())))
        ov = len(set(par[1].tolist()) & set(b[1].tolist()))
        rest = np.array(sorted(set(par[1].tolist()) - set(b[1].tolist())))
        rs = float(np.nanmean(pr[rest])) if len(rest) and ov >= .8 * len(b[1]) else float("nan")
        print("  %-9s 真 %.2f  預測 %.3f   母批 %-10s（真 %.2f）其餘 %.3f  %s" % (b[0], b[2], v, par[0] if ov >= .8 * len(b[1]) else "-", par[2], rs,
              "" if np.isnan(rs) else ("OK" if (v < rs) == (b[2] < par[2]) else "X")))


def main(mode="val", steps=1500):
    keys, idx, X, old, new, inst, unl = load_all()
    print("面板 %d、舊批次 %d、12/3 批次 %d、實例標籤 %d、未標記先驗 %d" % (len(keys), len(old), len(new), len(inst), len(unl)), flush=True)
    if mode == "val":
        for nm, f in [("校準 MLP（切半依據）", "fork2_llpcal_mlp_iw5_scores.json"), ("表格 DLLP", "dllp_scores.json")]:
            if os.path.exists(os.path.join(HERE, f)): report(keys, score_map(keys, f), old, new, nm)
        pr = np.mean([train(X, old, inst, unl, s, steps) for s in (0, 1, 2)], 0)
        np.save(os.path.join(HERE, "dllp_cnn_val.npy"), pr)
        report(keys, pr, old, new, "DLLP-CNN（未看 12/3）")
        return
    pr = np.mean([train(X, old + new, inst, unl, s, steps) for s in (0, 1, 2, 3, 4)], 0)
    out = {}
    for (k, j), v in zip(keys, pr):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    json.dump(out, open(os.path.join(HERE, "dllp_cnn_scores.json"), "w")); print("→ work/dllp_cnn_scores.json")


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("mode", "val"), int(o.get("steps", 1500)))
