# -*- coding: utf-8 -*-
"""conan-gpu 12/01（本機 RTX 5070 Ti）：pvpanel v3 = PV-HSD 三視角（v2：iron / pal / white）+ Hlimaaa 面板（印度 3 座電廠，ironbow 預覽）。
配方同 v2（work/conan_scripts/conan_pvpanel_v2_train.py；palette-DG 成對視角 + 0.08 一致性；ConvNeXt-Tiny 22k；AdamW OneCycle 1e-4；正例 8 倍；
擾動 = hotspot_cls.augment + gamma + 雜訊）。Hlimaaa 只有一個視角 → 成對 = 同一張的兩次不同擾動。
切分：PV-HSD 留出 = group_split_summary.json；Hlimaaa 留出 = sha256(群組) mod 5 == 0（conan_hl_panels.py，群組 = 電廠 + 飛行資料夾，不洩漏）。
選輪（split）= ½(PV 留出 pal AP + Hlimaaa 留出 AP)；all 模式用固定輪數。
每輪也印 AICUP 上色訓練（合成、沒看過 AICUP 標籤）三組場地 AUC / AP。
用法：python conan_pvpanel_v3_train.py prep
      python conan_pvpanel_v3_train.py split [epochs=9] [seed=0]
      python conan_pvpanel_v3_train.py all epochs=E [seed=0]
輸出 work/conan_pvpanel_v3_<split|all>_s<seed>_scores.json、work/runs/pvpanel_v3_<mode>_s<seed>_{xc.npy,hist.json}
"""
import json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", __import__("ext_path").dev(r"D:\AICUP_ext\hf_cache"))          # 本機：權重快取放 D:（C: 空間不足）
sys.path.insert(0, os.path.join(HERE, "conan_scripts"))
import conan_pvpanel_train as T                     # augment_view / auc / ap / predict / to_json（和 CONAN 版同一份）

D = __import__("ext_path").dev(r"D:\AICUP_ext\pvpanel_v3")
PV = __import__("ext_path").dev(r"D:\AICUP_ext\PV-HSD-2025"); HL = __import__("ext_path").dev(r"D:\AICUP_ext\Hlimaaa_India")
EVAL = __import__("ext_path").dev(r"D:\AICUP_ext\remote_bundle\conan_aicup_eval.npz")
CONS_W, BATCH = 0.08, 64


def prep():
    os.makedirs(D, exist_ok=True)
    z = np.load(os.path.join(PV, "conan_pv_crops.npz"))
    for k, v in (("iron", z["X"]), ("y", z["y"]), ("val", z["val"])):
        np.save(os.path.join(D, "pv_%s.npy" % k), v)
    v2 = np.load(os.path.join(PV, "conan_pv_crops_v2.npz"))
    np.save(os.path.join(D, "pv_pal.npy"), v2["Xpal"]); np.save(os.path.join(D, "pv_white.npy"), v2["Xwhite"])
    h = np.load(os.path.join(HL, "conan_hl_crops.npz"))
    np.save(os.path.join(D, "hl_X.npy"), h["X"]); np.save(os.path.join(D, "hl_y.npy"), h["y"]); np.save(os.path.join(D, "hl_val.npy"), h["val"])
    print("prep ok", {f: np.load(os.path.join(D, f), mmap_mode="r").shape for f in sorted(os.listdir(D))}, flush=True)


def main(mode, epochs, seed):
    import timm
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    L = lambda n: np.load(os.path.join(D, n), mmap_mode="r")
    PVV = [L("pv_iron.npy"), L("pv_pal.npy"), L("pv_white.npy")]; pvy = np.load(os.path.join(D, "pv_y.npy")).astype(int); pvval = np.load(os.path.join(D, "pv_val.npy"))
    HX = L("hl_X.npy"); hly = np.load(os.path.join(D, "hl_y.npy")).astype(int); hlval = np.load(os.path.join(D, "hl_val.npy"))
    npv = len(pvy); y = np.concatenate([pvy, hly]); val = np.concatenate([pvval, hlval])
    e = np.load(EVAL); Xc, yc, gf, Xt, tkeys = e["Xc"], e["y"].astype(int), e["gfold"], e["Xt"], e["tkeys"]
    tr = np.where(~val)[0] if mode == "split" else np.arange(len(y))
    pva, hla = np.where(pvval)[0], np.where(hlval)[0]
    print("v3 %s：訓練 %d（PV %d + Hlimaaa %d；hotspot %d）｜留出 PV %d（正 %d）、Hlimaaa %d（正 %d）" % (
        mode, len(tr), (tr < npv).sum(), (tr >= npv).sum(), y[tr].sum(), len(pva), pvy[pva].sum(), len(hla), hly[hla].sum()), flush=True)

    def get(i, v):
        return np.array(PVV[v][i] if i < npv else HX[i - npv], np.float32)

    model = timm.create_model(T.ARCH, pretrained=True, num_classes=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=T.LR * 0.3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=T.LR, total_steps=epochs * math.ceil(len(tr) / BATCH))
    yt = y[tr]; wts = np.where(yt == 1, 8.0, 1.0); wts /= wts.sum()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(yt == 0).sum() / (yt == 1).sum() / 4.0], device="cuda"))
    pv_pal_va = np.asarray(PVV[1][pva]); hl_va = np.asarray(HX[hla])
    hist = []; best = None
    for ep in range(epochs):
        model.train(); chosen = np.random.choice(tr, size=len(tr), p=wts); tot = 0.0; t0 = time.time()
        for b in range(0, len(chosen), BATCH):
            ix = chosen[b:b + BATCH]
            pa = [random.sample((0, 1, 2), 2) if i < npv else (0, 0) for i in ix]
            xa = np.stack([T.augment_view(get(i, p[0])) for i, p in zip(ix, pa)])
            xb = np.stack([T.augment_view(get(i, p[1])) for i, p in zip(ix, pa)])
            x = torch.from_numpy(np.concatenate([xa, xb])).cuda(); yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lo = model(x).squeeze(1).float()
            la, lb = lo[:len(ix)], lo[len(ix):]
            loss = 0.5 * (lossf(la, yb) + lossf(lb, yb)) + CONS_W * F.smooth_l1_loss(torch.sigmoid(la), torch.sigmoid(lb))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tot += float(loss.detach()) * len(ix)
        r = {"epoch": ep + 1, "loss": tot / len(chosen), "sec": time.time() - t0}
        if mode == "split":
            pp, ph = T.predict(model, pv_pal_va), T.predict(model, hl_va)
            r["pv_pal"] = (T.auc(pvy[pva], pp), T.ap(pvy[pva], pp)); r["hl"] = (T.auc(hly[hla], ph), T.ap(hly[hla], ph))
        pc = T.predict(model, Xc); r["aicup_all"] = (T.auc(yc, pc), T.ap(yc, pc))
        for f in (0, 1, 2):
            m = gf == f; r["aicup_f%d" % f] = (T.auc(yc[m], pc[m]), T.ap(yc[m], pc[m]))
        print("第 %d 輪 loss %.4f（%.0f s）｜PV 留出 pal %s｜Hlimaaa 留出 %s｜AICUP 上色 全 %.3f/%.3f、f0 %.3f/%.3f、f1 %.3f/%.3f、f2 %.3f/%.3f" % (
            ep + 1, r["loss"], r["sec"], "%.3f/%.3f" % r["pv_pal"] if "pv_pal" in r else "-", "%.3f/%.3f" % r["hl"] if "hl" in r else "-",
            *r["aicup_all"], *r["aicup_f0"], *r["aicup_f1"], *r["aicup_f2"]), flush=True)
        hist.append(r)
        key = 0.5 * (r["pv_pal"][1] + r["hl"][1]) if mode == "split" else ep
        if best is None or key > best[0]:
            best = (key, ep + 1, T.predict(model, Xt), pc)
    tag = "%s_s%d" % (mode, seed)
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    json.dump(hist, open(os.path.join(HERE, "runs", "pvpanel_v3_%s_hist.json" % tag), "w"), indent=1)
    np.save(os.path.join(HERE, "runs", "pvpanel_v3_%s_xc.npy" % tag), best[3])
    T.to_json(tkeys, best[2], os.path.join(HERE, "conan_pvpanel_v3_%s_scores.json" % tag))
    print("最佳輪：第 %d 輪（選輪分數 %.3f）→ work/conan_pvpanel_v3_%s_scores.json" % (best[1], best[0], tag), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    else:
        o = dict(a.split("=", 1) for a in sys.argv[2:])
        main(sys.argv[1], int(o.get("epochs", 9)), int(o.get("seed", 0)))
