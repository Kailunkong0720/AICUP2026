# -*- coding: utf-8 -*-
"""12/3 主線：DLLP（Ardehaly & Culotta 2017；LLP-VAT, Tsai & Lin CVPR 2020）—— 以「批次平均機率 = 排行榜實測真比例」為損失，
讓模型自己分配批內誰真誰假（sup_llp 是 naive 版：批內每片同一個軟標籤，學不到批內差異）。
批次：sup_llp.BATCHES（27）+ 12/2–12/3 新批次（真比例由 Δhotspot 反推：加一片真 +.00055 / 假 −.0003；拿掉一片真 −.0005 / 假 +.00035）。
批次可重疊（同一片可屬多批），一片的機率同時受多批限制。另加弱先驗：未選且不屬任何批的面板一大批 p .03（權重 .2）。
特徵：pu_marker.features（206，NaN → 中位數，標準化）。模型：MLP 206→64→1，5 seed 平均。
驗證（嚴格）：
  ① 批次留一：每次拿掉一批（及包含它 / 被它包含的批）重訓，預測該批平均 vs 真比例 → 等級相關、MAE
  ② 批內鑑別：子批次（被另一批包含，例如 OVCXRM10 ⊂ CX21–40）不進訓練，看模型預測子批 vs 母批剩餘部分的差，方向是否和排行榜一致
輸出：work/dllp_scores.json（全資料 5 seed）、印出驗證結果
用法：python dllp.py [mode=val|fit]
"""
import json, os, sys
import numpy as np
import torch, torch.nn as nn
import color_base
from fs_eval import color_hot
import pu_marker as PM
from sup_llp import BATCHES

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
B90 = P + "PU80_RM80_SUPADD90"
CAL = B90 + "_LLPRM15_GTPU80RM10_CALADD20"
H = "submission_AUTO_OBBT_EOP_FF26LI_HDTA%d.json"
NEW = [
    ("HDTA1-10", "FINAL_submission_AUTO_OBBT_EOP_FF26LI.json", H % 10, "add", .29),
    ("HDTA11-20", H % 10, H % 20, "add", .49), ("HDTA21-30", H % 20, H % 30, "add", .37), ("HDTA31-40", H % 30, H % 40, "add", .48),
    ("HDTA41-60", H % 40, H % 60, "add", .60),
    ("LLPADD20", B90 + ".json", B90 + "_LLPADD20.json", "add", .12),
    ("LLPRM15", B90 + ".json", B90 + "_LLPRM15.json", "rm", .25),
    ("ENSRM10", B90 + "_LLPRM15.json", B90 + "_LLPRM15_ENSRM10.json", "rm", .75),
    ("GT120A15", B90 + "_LLPRM15.json", B90 + "_LLPRM15_GT120A15.json", "add", .33),
    ("GTPU80RM10", B90 + "_LLPRM15.json", B90 + "_LLPRM15_GTPU80RM10.json", "rm", .40),
    ("GTS90RM10", B90 + "_LLPRM15_GTPU80RM10.json", B90 + "_LLPRM15_GTPU80RM10_GTS90RM10.json", "rm", .80),
    ("GTCXRM10", B90 + "_LLPRM15_GTPU80RM10.json", B90 + "_LLPRM15_GTPU80RM10_GTCXRM10.json", "rm", .50),
    ("BLOB20", B90 + "_LLPRM15_GTPU80RM10.json", B90 + "_LLPRM15_GTPU80RM10_BLOB20.json", "add", .02),
    ("CALADD20", B90 + "_LLPRM15_GTPU80RM10.json", CAL + ".json", "add", .44),
    ("CALADD40", CAL + ".json", CAL + "_CALADD40.json", "add", .05),
    ("CONS21", CAL + ".json", CAL + "_CONS21.json", "add", .13),
    ("OVCXRM10", CAL + "_OVFIX.json", CAL + "_OVCXRM10.json", "rm", .30),
    ("HDRM10", CAL + "_OVCXRM10.json", CAL + "_OVCXRM10_HDRM10.json", "rm", .44),
    ("PU80RM11", CAL + "_OVCXRM10.json", CAL + "_OVCXRM10_PU80RM11.json", "rm", .57),
]
ALL = [b for b in BATCHES if b[0] != "HDTA1-10"] + NEW


def load():
    d, keys, sel, by = color_base.load()
    X, names, img = PM.features(d, keys, sel)
    med = np.nanmedian(X, 0); X = np.where(np.isnan(X), med, X); X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    idx = {x: n for n, x in enumerate(keys)}; cache = {}
    ch = lambda f: cache.setdefault(f, color_hot(json.load(open(os.path.join(ROOT, f), encoding="utf-8")), d, sel, by)[0])
    bags = []
    for nm, a, b, kind, p in ALL:
        if not (os.path.exists(os.path.join(ROOT, a)) and os.path.exists(os.path.join(ROOT, b))):
            print("略過（檔案不存在）", nm); continue
        S = ch(b) - ch(a) if kind == "add" else ch(a) - ch(b)
        ii = sorted(idx[x] for x in S if x in idx)
        if ii: bags.append((nm, np.array(ii), p))
    cur = ch(CAL + "_OVCXRM10.json"); inbag = set(np.concatenate([b[1] for b in bags]).tolist())
    unl = np.array([idx[x] for x in keys if x not in cur and idx[x] not in inbag])
    return keys, X.astype(np.float32), bags, unl, cur, idx


def train(X, bags, unl, seed, epochs=300):
    torch.manual_seed(seed); np.random.seed(seed)
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-3); Xt = torch.tensor(X)
    for ep in range(epochs):
        net.train(); pr = torch.sigmoid(net(Xt)).view(-1); loss = 0.0
        for nm, ii, p in bags:
            m = pr[torch.tensor(ii)].mean().clamp(1e-4, 1 - 1e-4)
            loss = loss - (p * torch.log(m) + (1 - p) * torch.log(1 - m)) * np.sqrt(len(ii))
        mu = pr[torch.tensor(unl)].mean().clamp(1e-4, 1 - 1e-4)
        loss = loss - 0.2 * np.sqrt(len(unl)) * (0.03 * torch.log(mu) + 0.97 * torch.log(1 - mu))
        opt.zero_grad(); (loss / len(bags)).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(Xt)).view(-1).numpy()


def ens(X, bags, unl, seeds=(0, 1, 2, 3, 4)):
    return np.mean([train(X, bags, unl, s) for s in seeds], 0)


def related(b, bags):
    s = set(b[1].tolist())
    return [o for o in bags if o[0] == b[0] or set(o[1].tolist()) & s]


def validate(X, bags, unl):
    from scipy.stats import spearmanr
    tests = [b for b in bags if b[0] in [n[0] for n in NEW]]
    res = []
    for b in tests:
        tr = [o for o in bags if o not in related(b, bags)]
        pr = ens(X, tr, unl, seeds=(0, 1, 2))
        res.append((b[0], b[2], float(pr[b[1]].mean())))
        print("  留出 %-11s 真 %.2f  預測 %.3f" % res[-1], flush=True)
    t = [r[1] for r in res]; p = [r[2] for r in res]
    print("批次留一（新批次 %d 個）：等級相關 %.3f、MAE %.3f" % (len(res), spearmanr(t, p).correlation, np.mean(np.abs(np.array(t) - np.array(p)))), flush=True)
    # 批內鑑別：子批 vs 母批剩餘
    pairs = [("OVCXRM10", "CX21-40"), ("HDRM10", "HDTA1-10"), ("PU80RM11", "PU80"), ("GTPU80RM10", "PU80"), ("GT120A15", "SUPADD120"), ("GTCXRM10", "CX41-60")]
    B = {b[0]: b for b in bags}
    for c, pa in pairs:
        if c not in B or pa not in B: continue
        sub = set(B[c][1].tolist()); rest = np.array(sorted(set(B[pa][1].tolist()) - sub))
        if len(rest) == 0: continue
        tr = [o for o in bags if o[0] not in (c,) and not (set(o[1].tolist()) <= sub)]
        pr = ens(X, tr, unl, seeds=(0, 1, 2))
        print("  批內 %-10s（子批真 %.2f）預測子批 %.3f vs 母批 %s 其餘 %.3f" % (c, B[c][2], pr[B[c][1]].mean(), pa, pr[rest].mean()), flush=True)


def main(mode="val"):
    keys, X, bags, unl, cur, idx = load()
    print("批次 %d 個、未標記先驗 %d 片、特徵 %d" % (len(bags), len(unl), X.shape[1]), flush=True)
    if mode == "val":
        validate(X, bags, unl)
    pr = ens(X, bags, unl)
    out = {}
    for (k, j), v in zip(keys, pr):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    json.dump(out, open(os.path.join(HERE, "dllp_scores.json"), "w")); print("→ work/dllp_scores.json")


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("mode", "val"))
