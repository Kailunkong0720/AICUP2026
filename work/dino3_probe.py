# -*- coding: utf-8 -*-
"""DINOv3 凍結特徵 + 線性分類器（11/25 晚）：彩色 hotspot 新判斷者，沒有 seed 變異（palette-DG 6 seed 版曾因 seed 差異 −0.0117）。
特徵：DINOv3 ViT-B/16（timm vit_base_patch16_dinov3.lvd1689m，使用者同意下載）凍結，輸入 = 面板灰階切圖（hotspot_cls 64×96 的第 3 通道，
放大到 128×192、複製成 3 通道、ImageNet 正規化）→ CLS + patch 平均 + patch 最大 + 「最熱 patch 的特徵」；
再加 4 個亮度純量（z 通道平均 / 最大、local 通道最大 / 98 分位：和同圖面板比的熱度）。
訓練：灰階標註切圖 + 測試調色盤上色視角（palette-DG 快取，同一標籤）一起，標準化後 L2 邏輯迴歸（class_weight balanced）。
驗證：留出 G04（216 正樣本），印 AP 與前 216 命中（灰階 / 上色兩種）；C 在 {0.01, 0.1, 1} 中看驗證，最後全資料用選定的 C。
用法：python dino3_probe.py [C=auto] [arch=vitb|vitl|vith|cnb]（vith 權重在 D:/AICUP_ext/hf_cache，需設 HF_HUB_CACHE）
輸出：work/dino3_probe_<arch>_scores.json（{影像: {面板序號: 機率}}）
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import hotspot_cls as H
from train_pdg import CACHE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NAMES = {"vitb": "vit_base_patch16_dinov3.lvd1689m", "vitl": "vit_large_patch16_dinov3.lvd1689m", "vith": "vit_huge_plus_patch16_dinov3.lvd1689m", "cnb": "convnext_base.dinov3_lvd1689m"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def feats(model, arch, X, dev="cuda", bs=256):
    out = []
    with torch.no_grad():
        for b in range(0, len(X), bs):
            x = torch.from_numpy(np.asarray(X[b:b + bs], np.float32)).to(dev)
            g = x[:, 2:3].clamp(0, 1)
            img = F.interpolate(g, scale_factor=2, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
            img = (img - MEAN.to(dev)) / STD.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                t = model.forward_features(img)
            t = t.float()
            if arch.startswith("vit"):
                npre = model.num_prefix_tokens
                cls, pt = t[:, 0], t[:, npre:]
                # 最熱 patch：灰階 16×16 平均池化後最大的位置
                heat = F.avg_pool2d(F.interpolate(g, scale_factor=2, mode="bilinear", align_corners=False), 16).flatten(1)
                hot = pt[torch.arange(len(pt)), heat.argmax(1)]
                f = torch.cat([cls, pt.mean(1), pt.amax(1), hot], 1)
            else:
                fm = t.flatten(2)
                f = torch.cat([fm.mean(2), fm.amax(2)], 1)
            sc = torch.stack([x[:, 0].mean((1, 2)), x[:, 0].amax((1, 2)), x[:, 1].amax((1, 2)),
                              torch.quantile(x[:, 1].flatten(1), 0.98, dim=1)], 1)
            out.append(torch.cat([f, sc * 10], 1).cpu().numpy())
    return np.concatenate(out)


def main(arch="vitb", C=None):
    import timm
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import average_precision_score as AP
    import quad_refine as Q
    torch.cuda.set_per_process_memory_fraction(0.3)
    t0 = time.time()
    model = timm.create_model(NAMES[arch], pretrained=True, num_classes=0).cuda().eval()
    H.set_crop(64, 96); H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    c = np.load(CACHE, allow_pickle=False)
    Xc = c["X_color"]
    assert np.array_equal(ids.astype(str), c["ids"].astype(str))
    Fg, Fc = feats(model, arch, Xg), feats(model, arch, Xc)
    print("訓練特徵 %s（%.0f s）" % (Fg.shape, time.time() - t0), flush=True)
    g = Q.groups(); grp = np.array([g.get(str(i), "?") for i in ids])
    va = grp == "G04"; tr = ~va
    best = None
    for c_ in ([C] if C else [0.0003, 0.001, 0.003, 0.01]):
        sc = StandardScaler().fit(np.concatenate([Fg[tr], Fc[tr]]))
        clf = LogisticRegression(C=c_, class_weight="balanced", max_iter=3000)
        clf.fit(sc.transform(np.concatenate([Fg[tr], Fc[tr]])), np.concatenate([y[tr], y[tr]]))
        msg = "C=%g" % c_; n = int(y[va].sum()); aps = []
        for nm, F_ in (("灰階", Fg[va]), ("上色", Fc[va])):
            p = clf.predict_proba(sc.transform(F_))[:, 1]
            top = np.argsort(-p)[:n]; aps.append(AP(y[va], p))
            msg += "｜%s AP %.3f、前 %d 命中 %d" % (nm, aps[-1], n, int(y[va][top].sum()))
        print(msg, flush=True)
        if best is None or aps[1] > best[1]:
            best = (c_, aps[1])
    c_ = best[0]
    sc = StandardScaler().fit(np.concatenate([Fg, Fc]))
    clf = LogisticRegression(C=c_, class_weight="balanced", max_iter=3000).fit(sc.transform(np.concatenate([Fg, Fc])), np.concatenate([y, y]))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    out = {}
    for k in sorted(d):
        v = d[k]; js = [j for j, o in enumerate(v) if o.get("color")]
        if not js:
            continue
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [v[j]["points"] for j in js])
        X = np.stack([H.make_input(gray, v[j]["points"], med, std) for j in js])
        p = clf.predict_proba(sc.transform(feats(model, arch, X)))[:, 1]
        for j, s in zip(js, p):
            out.setdefault(k, {})[str(j)] = round(float(s), 6)
    path = os.path.join(HERE, "dino3_probe_%s_scores.json" % arch)
    json.dump(out, open(path, "w", encoding="utf-8"))
    print("→ %s（C=%g，%d 片，%.0f s）" % (path, c_, sum(len(v) for v in out.values()), time.time() - t0), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("arch", "vitb"), float(o["C"]) if "C" in o else None)
