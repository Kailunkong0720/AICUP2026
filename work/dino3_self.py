# -*- coding: utf-8 -*-
"""彩色 hotspot：DINOv3 特徵空間的交叉擬合自我訓練（11/25 晚）。
動機：合成上色驗證（G04 上色視角）和真實彩色測試有落差（10/20 det1 教訓）；共識分類器（cons，用彩色測試的偽標籤訓練）曾 +0.0027。
做法（不看答案、不用排行榜已知集）：
  特徵：DINOv3 ViT-L/16 凍結（timm vit_large_patch16_dinov3.lvd1689m）
    view=gray：灰階通道（同 dino3_probe）；view=rgb：真實偽彩色 RGB 切圖（inp_crops.npz，外擴 30%，224×224）
  偽標籤：正 = 目前最終檔的彩色 hotspot（900 片）；負 = 未選且主版本 mix 名次 > 1,400；邊界（未選、名次 ≤ 1,400）不參與訓練
  交叉擬合：彩色影像依檔名雜湊分 5 折，每折用其他 4 折的偽標籤訓練 L2 邏輯迴歸（標準化、balanced），預測本折所有面板
  → 每片面板的分數都來自「沒看過它自己標籤」的模型（避免記住現有選片）。
輸出 work/dino3_self_<view>_scores.json（{影像: {面板序號: 機率}}）
用法：python dino3_self.py [view=gray|rgb|both] [C=0.01]
"""
import json, os, sys, zlib
import numpy as np
import torch, timm
import torch.nn.functional as F
import hotspot_cls as H
import dino3_probe as D
import syn_eval as SE
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def rgb_feats(model, X, bs=128):
    out = []
    with torch.no_grad():
        for b in range(0, len(X), bs):
            x = torch.from_numpy(X[b:b + bs]).cuda().permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - MEAN.cuda()) / STD.cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                t = model.forward_features(x).float()
            pt = t[:, model.num_prefix_tokens:]
            # 面板本體（外擴 30% 的中央）patch：14×14 格中央約 11×11
            side = int(round(pt.shape[1] ** 0.5)); g = pt.view(len(pt), side, side, -1)
            a = int(round(side * 0.115)); inner = g[:, a:side - a, a:side - a].flatten(1, 2)
            out.append(torch.cat([t[:, 0], inner.mean(1), inner.amax(1), pt.mean(1)], 1).cpu().numpy())
    return np.concatenate(out)


def gray_inputs(keys, T):
    by = {}
    for n, (k, j) in enumerate(keys):
        by.setdefault(k, []).append((n, j))
    X = np.zeros((len(keys), 3, 96, 64), np.float32)
    H.set_crop(64, 96); H.set_margin(0)
    for k in sorted(by):
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [T[k][j]["points"] for j in [j for _, j in by[k]]])
        for n, j in by[k]:
            X[n] = H.make_input(gray, T[k][j]["points"], med, std)
    return X


def main(view="both", C=0.01):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    torch.cuda.set_per_process_memory_fraction(0.3)
    C_, d, keys0, sel, by, KT, KF = SE.known()
    T = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    import inp_color
    keys, Xrgb, _ = inp_color.load_crops()                     # 彩色面板順序（sorted 影像、面板序號）
    cache = os.path.join(HERE, "runs", "dino3_self_feats.npz")
    if os.path.exists(cache):
        z = np.load(cache); Fg, Fr = z["Fg"], z["Fr"]
    else:
        m = timm.create_model(D.NAMES["vitl"], pretrained=True, num_classes=0).cuda().eval()
        Fg = D.feats(m, "vitl", gray_inputs(keys, T))
        Fr = rgb_feats(m, Xrgb)
        np.savez(cache, Fg=Fg, Fr=Fr)
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_AUTO_OBBT_EOP.json"), encoding="utf-8"))
    cur, _ = color_hot(S, d, sel, by)
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    order = np.argsort(-mix, kind="stable"); mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    pos = np.array([(k, j) in cur for k, j in keys]); neg = ~pos & (mrank > 1400)
    fold = np.array([zlib.crc32(k.encode()) % 5 for k, _ in keys])
    print("彩色面板 %d：偽正 %d、偽負 %d、邊界不訓練 %d" % (len(keys), pos.sum(), neg.sum(), (~pos & ~neg).sum()), flush=True)
    views = {"gray": Fg, "rgb": Fr, "both": np.concatenate([Fg, Fr], 1)}
    for v in ([view] if view != "all" else ["gray", "rgb", "both"]):
        Fx = views[v]; p = np.zeros(len(keys))
        for f in range(5):
            tr = (fold != f) & (pos | neg); te = fold == f
            sc = StandardScaler().fit(Fx[tr])
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(Fx[tr]), pos[tr].astype(int))
            p[te] = clf.predict_proba(sc.transform(Fx[te]))[:, 1]
        out = {}
        for (k, j), s in zip(keys, p):
            out.setdefault(k, {})[str(j)] = round(float(s), 6)
        path = os.path.join(HERE, "dino3_self_%s_scores.json" % v)
        json.dump(out, open(path, "w", encoding="utf-8"))
        lab = np.array([1 if x in KT else (0 if x in KF else -1) for x in keys]); m_ = lab >= 0
        print("%s：偽標籤交叉擬合 AUC（正 vs 負）%.4f｜已知真 vs 已知假 AUC %.3f → %s" % (
            v, H.auc(pos[pos | neg].astype(int), p[pos | neg]), H.auc(lab[m_], p[m_]), os.path.basename(path)), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("view", "all"), float(o.get("C", 0.01)))
