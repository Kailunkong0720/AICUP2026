# -*- coding: utf-8 -*-
"""12/4 主線：DLLP-CNN 第 2 版 —— 加入 12/4 五次實測（不動 dllp_cnn.py 與其快取分數檔，repro 第 58 步仍用第 1 版）。
新批次：
  純批次（真比例由 Δhotspot 反推）：CNNADD10（MH110 → +10，Δh +.00499，約 .94）、CNNRM10（MH110 → −10，Δh +.00234，約 .14）
  混合批次（同一檔裡有加有刪，無法拆成兩個比例）：損失改為「模型預測的 Δhotspot = 實測 Δhotspot」
     預測 Δh = Σ_加 (.00085·p − .0003) + Σ_刪 (.00035 − .00085·p)，誤差以 .0008（約一片）為單位平方
     SEGA：10:10 → 40:20（加 30 刪 10）Δh −.00361；SEGB：40:20 → 60:30（加 20 刪 10）Δh +.00432
mode=val2：留一驗證 —— 用 SEGA 訓練預測 SEGB 的 Δh、用 SEGB 訓練預測 SEGA（各 3 seed）；對照第 1 版預測
mode=fit2：全部（5 seed）→ work/dllp_cnn2_scores.json
用法：python dllp_cnn2.py mode=val2|fit2 [steps=1500]
"""
import json, os, random, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import dllp_cnn as DC
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MH = DC.MH
NEW4 = [("CNNADD10", MH + ".json", MH + "_CNNADD10.json", "add", +0.00499),
        ("CNNRM10", MH + ".json", MH + "_CNNRM10.json", "rm", +0.00234)]
MIX4 = [("SEGA", MH + "_CNNADD10_CNNRM10.json", MH + "_CNNADD40_CNNRM20.json", -0.00361),
        ("SEGB", MH + "_CNNADD40_CNNRM20.json", MH + "_CNNADD60_CNNRM30.json", +0.00432)]


def load2():
    import color_base
    from fs_eval import color_hot
    keys, idx, X, old, new, inst, unl = DC.load_all()
    d, _, sel, by = color_base.load(); cache = {}
    ch = lambda f: cache.setdefault(f, color_hot(json.load(open(os.path.join(ROOT, f), encoding="utf-8")), d, sel, by)[0])
    pure = []
    for nm, a, b, kind, v in NEW4:
        S = ch(b) - ch(a) if kind == "add" else ch(a) - ch(b)
        ii = np.array(sorted(idx[x] for x in S if x in idx)); pure.append((nm, ii, DC.rate(kind, len(ii), v)))
        print("  12/4 純批次 %-8s %2d 片 真比例 %.2f" % (nm, len(ii), pure[-1][2]))
    mix = []
    for nm, a, b, dh in MIX4:
        ia = np.array(sorted(idx[x] for x in ch(b) - ch(a) if x in idx)); ir = np.array(sorted(idx[x] for x in ch(a) - ch(b) if x in idx))
        mix.append((nm, ia, ir, dh)); print("  12/4 混合批次 %s 加 %d 刪 %d Δh %+.5f" % (nm, len(ia), len(ir), dh))
    return keys, idx, X, old + new + pure, mix, inst, unl


def pred_dh(p, ia, ir):
    return (0.00085 * p[ia] - 0.0003).sum() + (0.00035 - 0.00085 * p[ir]).sum()


def train2(X, bags, mix, inst, unl, seed, steps, wmix=0.2):
    import torchvision
    torch.manual_seed(seed); rng = random.Random(seed); np.random.seed(seed)
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc = nn.Linear(512, 1); net = net.cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps)
    ik = list(inst); iv = np.array([inst[i] for i in ik], np.float32); ul = unl.tolist()
    wb = np.sqrt([len(b[1]) for b in bags]); wb = wb / wb.sum()
    net.train()
    for st in range(steps):
        bs = np.random.choice(len(bags), min(10, len(bags)), replace=False, p=wb)
        parts, seg = [], []
        for bi in bs:
            ii = bags[bi][1]; ii = ii if len(ii) <= 48 else np.random.choice(ii, 48, replace=False)
            seg.append((sum(len(q) for q in parts), len(ii), bags[bi][2], np.sqrt(len(bags[bi][1])))); parts.append(np.asarray(ii))
        mseg = []
        for nm, ia, ir, dh in mix:
            a0 = sum(len(q) for q in parts); parts.append(ia); a1 = a0 + len(ia); parts.append(ir); mseg.append((a0, a1, a1 + len(ir), dh))
        n_bag = sum(len(q) for q in parts)
        si = rng.sample(range(len(ik)), min(48, len(ik))); ui = rng.sample(ul, 48)
        allx = np.concatenate(parts + [np.array([ik[s] for s in si]), np.array(ui)]).astype(np.int64)
        xb = X[allx]
        if rng.random() < .5: xb = xb[:, :, ::-1]
        if rng.random() < .5: xb = xb[:, ::-1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = net(DC.T(xb).cuda()).float().view(-1)
        pr = torch.sigmoid(lo)
        lb = 0.0; ws = 0.0
        for a, n, p, w in seg:
            m = pr[a:a + n].mean().clamp(1e-4, 1 - 1e-4)
            lb = lb - w * (p * torch.log(m) + (1 - p) * torch.log(1 - m)); ws += w
        lb = lb / ws
        lm = 0.0
        for a0, a1, a2, dh in mseg:
            pd = (0.00085 * pr[a0:a1] - 0.0003).sum() + (0.00035 - 0.00085 * pr[a1:a2]).sum()
            lm = lm + ((pd - dh) / 0.0008) ** 2
        yi = torch.tensor(iv[si]).cuda()
        li = F.binary_cross_entropy_with_logits(lo[n_bag:n_bag + len(si)], yi)
        mu = pr[n_bag + len(si):].mean().clamp(1e-4, 1 - 1e-4)
        lu = -(0.03 * torch.log(mu) + 0.97 * torch.log(1 - mu))
        loss = lb + 0.5 * li + 0.2 * lu + wmix * lm
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if st % 500 == 0: print("    seed %d step %d loss %.4f (bag %.4f mix %.4f)" % (seed, st, loss.item(), lb.item(), float(lm)), flush=True)
    if os.environ.get("DLLP_SAVE"): torch.save(net.state_dict(), os.environ["DLLP_SAVE"] + "_s%d.pt" % seed)   # 12/10：存權重（預設不存，結果不變）
    net.eval(); out = np.zeros(len(X), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for a in range(0, len(X), 1024):
            xb = X[a:a + 1024]
            out[a:a + 1024] = ((torch.sigmoid(net(DC.T(xb).cuda()).float().view(-1)) + torch.sigmoid(net(DC.T(xb[:, :, ::-1]).cuda()).float().view(-1))) / 2).cpu().numpy()
    return out


def main(mode="val2", steps=1500):
    keys, idx, X, bags, mix, inst, unl = load2()
    print("批次 %d、混合 %d" % (len(bags), len(mix)), flush=True)
    if mode == "val2":
        S1 = DC.score_map(keys, "dllp_cnn_scores.json")
        for nm, ia, ir, dh in mix:
            print("第 1 版預測 %s Δh %+.5f（實測 %+.5f）" % (nm, pred_dh(S1, ia, ir), dh))
        for k in range(len(mix)):
            tr = [m for j, m in enumerate(mix) if j != k]; nm, ia, ir, dh = mix[k]
            pr = np.mean([train2(X, bags, tr, inst, unl, s, steps) for s in (0, 1, 2)], 0)
            print("【留出 %s】第 2 版預測 Δh %+.5f（實測 %+.5f）；加片平均 %.3f、刪片平均 %.3f" % (nm, pred_dh(pr, ia, ir), dh, pr[ia].mean(), pr[ir].mean()), flush=True)
            np.save(os.path.join(HERE, "dllp_cnn2_val_no%s.npy" % nm), pr)
        return
    pr = np.mean([train2(X, bags, mix, inst, unl, s, steps) for s in (0, 1, 2, 3, 4)], 0)
    for nm, ia, ir, dh in mix:
        print("全資料 %s 預測 Δh %+.5f（實測 %+.5f）" % (nm, pred_dh(pr, ia, ir), dh))
    out = {}
    for (k, j), v in zip(keys, pr):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    json.dump(out, open(os.path.join(HERE, "dllp_cnn2_scores.json"), "w")); print("→ work/dllp_cnn2_scores.json")


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("mode", "val2"), int(o.get("steps", 1500)))
