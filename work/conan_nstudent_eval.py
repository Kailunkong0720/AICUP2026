# -*- coding: utf-8 -*-
"""conan-gpu 12/01：比賽技巧離線驗證 ④「測試域 noisy student（交叉擬合偽標籤）」能否在 f3 之後補到尾段。
來源技巧：Noisy Student（Xie et al. CVPR 2020，arXiv 1911.04252）、Global Wheat 第 1 名多輪測試域偽標籤、Kaggle 的 out-of-fold 偽標籤
（避免學生直接背老師答案 → 確認偏誤）、CBST / FreeMatch 的保守比例。
模擬（上色訓練 = 離線「沒有標籤的測試域」，訓練時完全不看真標籤）：
  老師 = f3（rank dt + rank PV-HSD + rank HSA R0，和 CX 同）→ 偽標籤：前 P 片 = 正、後 70% = 負、中間不用。
  學生 = ConvNeXt-Tiny 22k（同 pvpanel 配方：augment_view、正例 8 倍、AdamW OneCycle 1e-4），面板裁切 = conan_aicup_eval.npz 的 Xc。
  交叉擬合：影像依雜湊分 2 半，A 半訓練 → 預測 B 半，反之亦然（學生從沒看過自己要打分的面板的偽標籤）。
  P ∈ {300, 600}（事先固定；真 hotspot 444）。
評估：學生單獨、f3 + 學生、f4（+ pvpanel_v2）+ 學生 vs f3 / f4 的 AP 與尾段準度（fork3_tail_eval 指標；尾段以 f3 拿掉前 T）。
只評估、不出上傳檔。用法：python conan_nstudent_eval.py [epochs=4]
"""
import hashlib, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", __import__("ext_path").dev(r"D:\AICUP_ext\hf_cache"))
sys.path.insert(0, os.path.join(HERE, "conan_scripts"))
import conan_pvpanel_train as T
import fork3_tail_eval as FT
from mix_scores import pct_rank
from conan_card_eval import img_ids

EVAL = __import__("ext_path").dev(r"D:\AICUP_ext\remote_bundle\conan_aicup_eval.npz")


def train_predict(X, lab, tr, te, epochs, seed):
    import timm
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = timm.create_model(T.ARCH, pretrained=True, num_classes=1).cuda()
    idx = tr[lab[tr] >= 0]; yt = lab[idx]
    opt = torch.optim.AdamW(model.parameters(), lr=T.LR * 0.3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=T.LR, total_steps=epochs * math.ceil(len(idx) / 64))
    w = np.where(yt == 1, 8.0, 1.0); w /= w.sum()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(yt == 0).sum() / max((yt == 1).sum(), 1) / 4.0], device="cuda"))
    for ep in range(epochs):
        model.train(); ch = np.random.choice(np.arange(len(idx)), size=len(idx), p=w)
        for b in range(0, len(ch), 64):
            j = ch[b:b + 64]
            x = torch.from_numpy(np.stack([T.augment_view(np.asarray(X[idx[k]], np.float32)) for k in j])).cuda()
            yb = torch.from_numpy(yt[j].astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lo = model(x).squeeze(1).float()
            lossf(lo, yb).backward(); opt.step(); sched.step()
    return T.predict(model, np.asarray(X[te]))


def evaluate(name, s, y, fold, f3):
    N = len(y); aps = [FT.ap(y[fold == f], s[fold == f]) for f in (0, 1, 2)]; tl = []
    for Tn in (300, 600, 1000):
        for K in (20, 50):
            v = []
            for f in (0, 1, 2):
                m = fold == f
                v.append(FT.tail(y[m], s[m], f3[m], int(round(Tn * m.sum() / N)), max(5, int(round(K * m.sum() / N)))))
            tl.append(np.mean(v))
    print("%-26s %6.3f %20s %8.3f %s" % (name, FT.ap(y, s), " ".join("%.3f" % x for x in aps), np.mean(tl), " ".join("%.3f" % x for x in tl)), flush=True)


def main(epochs, Ps=(300, 600), seeds=(0,)):
    S, y, fold = FT.load(); img = img_ids()
    X = np.load(EVAL)["Xc"]; assert len(X) == len(y)
    R = {k: pct_rank(v) for k, v in S.items()}
    f3 = (R["dt"] + R["pvhsd"] + R["hsa_r0"]) / 3; f4 = (3 * f3 + R["pvpanel_v2"]) / 4
    half = np.array([int(hashlib.sha256(i.encode()).hexdigest(), 16) % 2 for i in img])
    print("%-26s %6s %20s %8s %s" % ("分數", "AP", "fold AP 0/1/2", "尾段均", "T300K20 T300K50 T600K20 T600K50 T1000K20 T1000K50"))
    evaluate("f3", f3, y, fold, f3); evaluate("f4", f4, y, fold, f3)
    o = np.argsort(-f3, kind="stable"); rk = np.empty(len(y), int); rk[o] = np.arange(len(y))
    for P in Ps:
        lab = np.full(len(y), -1); lab[rk < P] = 1; lab[rk >= int(0.3 * len(y))] = 0
        print("P=%d：偽標籤正 %d（其中真 %d）、負 %d（其中真 %d）" % (P, (lab == 1).sum(), y[lab == 1].sum(), (lab == 0).sum(), y[lab == 0].sum()), flush=True)
        acc = []
        for sd in seeds:
            st = np.zeros(len(y)); t0 = time.time()
            for h in (0, 1):
                st[half == 1 - h] = train_predict(X, lab, np.where(half == h)[0], np.where(half == 1 - h)[0], epochs, seed=h + 10 * sd)
            print("  學生訓練 seed %d：%.0f s" % (sd, time.time() - t0), flush=True)
            np.save(os.path.join(HERE, "runs", "conan_nstudent_P%d%s.npy" % (P, "" if sd == 0 else "_s%d" % sd)), st)
            evaluate("student P%d seed %d" % (P, sd), st, y, fold, f3); acc.append(pct_rank(st))
        rs = np.mean(acc, 0); st = rs
        evaluate("student P%d（%d seed 平均）" % (P, len(seeds)), st, y, fold, f3)
        evaluate("f3+student P%d" % P, (3 * f3 + rs) / 4, y, fold, f3)
        evaluate("f4+student P%d" % P, (4 * f4 + rs) / 5, y, fold, f3)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("epochs", 4)), tuple(int(x) for x in o.get("P", "300,600").split(",")), tuple(int(x) for x in o.get("seeds", "0").split(",")))
