# -*- coding: utf-8 -*-
"""INP-Former（Luo et al., CVPR 2025「Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection」，
官方程式碼 github.com/luow23/INP-Former，MIT；11/25 使用者同意下載）當彩色 hotspot 的新判斷者。
特點：從「每張輸入圖自己」抽出正常原型（INP），用原型引導解碼器重建凍結 DINOv2 的多層特徵；重建不好的區域 = 異常。
和舊的無監督判斷者（an_knn = 同圖面板間 kNN、DINOv2 互評分、RPCA）不同：
  - 直接在「真實彩色測試面板」（RGB 偽彩色，不轉灰階、沒有上色落差）上訓練，不需要任何標註；
  - 每片面板外擴 30%（含鄰片當參照），只在「面板本體」範圍內取異常分數（前 1% 像素平均，同論文）。
訓練資料：所有彩色測試面板，排除目前混合分數前 15%（降低真 hotspot 混入，同 syn_hot.py）。
骨幹：DINOv2 ViT-B/14 reg4（dl.fbaipublicfiles.com 官方權重，D:\\AICUP_ext\\weights），凍結；其餘設定照官方 Single-Class
（目標層 2～9、兩組融合、INP 6 個、StableAdamW lr 1e-3→1e-4、梯度裁切 0.1、hm 損失 y=3 + 0.2 × gather 損失）。
輸入 224×224（16×16 patch）。
用法：python inp_color.py [src=D:\\AICUP_ext\\INP-Former_src\\INP-Former-main] [epochs=4] [seed=1] [tag=]
輸出：work/inp_scores<tag>.json（{影像: {面板序號: 分數}}，給 syn_eval.py 篩選）
"""
import json, math, os, random, sys, time
from functools import partial
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SZ, STORE, MG = 224, 128, 0.3
WEIGHTS = __import__("ext_path").dev(r"D:\AICUP_ext\weights\dinov2_vitb14_reg4_pretrain.pth")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
# 外擴 30% 後，面板本體在切圖中的範圍（比例）
I0, I1 = (1 - 1 / (1 + MG)) / 2, 1 - (1 - 1 / (1 + MG)) / 2


def warp_rgb(img, poly, size):
    rect = cv2.minAreaRect(np.asarray(poly, np.float32))
    rect = (rect[0], (rect[1][0] * (1 + MG), rect[1][1] * (1 + MG)), rect[2])
    box = cv2.boxPoints(rect)
    c = box.mean(0)
    box = box[np.argsort(np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0]))]
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, -1, axis=0)
    dst = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    M = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def load_crops():
    cache = os.path.join(HERE, "inp_crops.npz")
    T = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    keys = [(k, j) for k in sorted(T) for j, o in enumerate(T[k]) if o.get("color")]
    if os.path.exists(cache):
        return keys, np.load(cache)["X"], T
    X = np.zeros((len(keys), STORE, STORE, 3), np.uint8)
    by = {}
    for n, (k, j) in enumerate(keys):
        by.setdefault(k, []).append((n, j))
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for n, j in by[k]:
            X[n] = warp_rgb(img, T[k][j]["points"], STORE)
    np.savez(cache, X=X)
    return keys, X, T


def to_tensor(xb, dev):
    x = torch.from_numpy(xb).to(dev).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(SZ, SZ), mode="bilinear", align_corners=False)
    return (x - MEAN.to(dev)) / STD.to(dev)


def build(src):
    sys.path.insert(0, src)
    from models.uad import INP_Former
    from models.vision_transformer import Mlp, Aggregation_Block, Prototype_Block
    from dinov2.models import vision_transformer as vtd
    enc = vtd.vit_base(patch_size=14, img_size=518, block_chunks=0, init_values=1e-8, num_register_tokens=4,
                       interpolate_antialias=False, interpolate_offset=0.1)
    miss, unexp = enc.load_state_dict(torch.load(WEIGHTS, map_location="cpu"), strict=False)
    print("DINOv2 載入：缺 %d、多 %d" % (len(miss), len(unexp)), flush=True)
    D, Hh = 768, 12
    bott = nn.ModuleList([Mlp(D, D * 4, D, drop=0.)])
    inp = nn.ParameterList([nn.Parameter(torch.randn(6, D)) for _ in range(1)])
    ext = nn.ModuleList([Aggregation_Block(dim=D, num_heads=Hh, mlp_ratio=4., qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8))])
    dec = nn.ModuleList([Prototype_Block(dim=D, num_heads=Hh, mlp_ratio=4., qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8))
                         for _ in range(8)])
    model = INP_Former(encoder=enc, bottleneck=bott, aggregation=ext, decoder=dec, target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
                       remove_class_token=True, fuse_layer_encoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
                       fuse_layer_decoder=[[0, 1, 2, 3], [4, 5, 6, 7]], prototype_token=inp)
    trainable = nn.ModuleList([bott, dec, ext, inp])
    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0); nn.init.constant_(m.weight, 1.0)
    from optimizers import StableAdamW
    return model, trainable, StableAdamW


def hm_loss(a, b, y=3):
    """官方 global_cosine_hm_adaptive：重建差的位置梯度放大（(d / mean d)^y）。"""
    loss = 0
    for a_, b_ in zip(a, b):
        a_ = a_.detach()
        with torch.no_grad():
            pd = 1 - F.cosine_similarity(a_, b_).unsqueeze(1)
            factor = (pd / pd.mean()) ** y
        loss = loss + torch.mean(1 - F.cosine_similarity(a_.reshape(a_.shape[0], -1), b_.reshape(b_.shape[0], -1)))
        b_.register_hook(lambda g, f=factor: g * f.expand_as(g))
    return loss / len(a)


def gauss_kernel(k=5, s=4):
    x = torch.arange(k).float() - (k - 1) / 2
    g = torch.exp(-(x[:, None] ** 2 + x[None] ** 2) / (2 * s * s)); g = g / g.sum()
    return g.view(1, 1, k, k)


def main(src, epochs=4, seed=1, tag=""):
    torch.cuda.set_per_process_memory_fraction(0.45)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    from color_view_nms import FIELDS, WEIGHTS as W, pct_rank
    keys, X, T = load_crops()
    n = len(keys)
    R = np.zeros(n)
    for f, w in zip(FIELDS, W):
        R += w * pct_rank(np.array([T[k][j][f] for k, j in keys], float))
    train = np.where(R < np.percentile(R, 85))[0]
    print("彩色面板 %d；訓練（排除目前混合前 15%%）%d" % (n, len(train)), flush=True)
    dev = "cuda"
    model, trainable, StableAdamW = build(src)
    model = model.to(dev)
    BS = 16
    iters = epochs * (len(train) // BS)
    opt = StableAdamW([{"params": trainable.parameters()}], lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (it + 1) / warm if it < warm else
                                              0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, iters - warm))))
    t0 = time.time(); it = 0
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(train); tot = []
        for b in range(0, len(perm) - BS + 1, BS):
            xb = X[perm[b:b + BS]].copy()
            if random.random() < 0.5:
                xb = xb[:, :, ::-1]
            if random.random() < 0.5:
                xb = xb[:, ::-1]
            x = to_tensor(np.ascontiguousarray(xb), dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                en, de, g = model(x)
            en = [e.float() for e in en]; de = [d.float() for d in de]
            loss = hm_loss(en, de) + 0.2 * g.float()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
            opt.step(); sched.step(); it += 1; tot.append(loss.item())
        print("epoch %d loss %.4f（%.0f s）" % (ep + 1, np.mean(tot), time.time() - t0), flush=True)
    model.eval(); gk = gauss_kernel().to(dev)
    i0, i1 = int(round(I0 * SZ)), int(round(I1 * SZ))
    sc = np.zeros(n); sc_all = np.zeros(n)
    with torch.no_grad():
        for b in range(0, n, 64):
            x = to_tensor(X[b:b + 64], dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                en, de, _ = model(x)
            maps = [1 - F.cosine_similarity(e.float(), d.float()).unsqueeze(1) for e, d in zip(en, de)]
            amap = torch.cat([F.interpolate(m, size=(SZ, SZ), mode="bilinear", align_corners=True) for m in maps], 1).mean(1, keepdim=True)
            amap = F.conv2d(amap, gk, padding=2)
            inner = amap[:, 0, i0:i1, i0:i1].flatten(1)
            k = max(1, int(inner.shape[1] * 0.01))
            sc[b:b + 64] = torch.topk(inner, k, dim=1)[0].mean(1).cpu().numpy()
            fl = amap.flatten(1); k2 = max(1, int(fl.shape[1] * 0.01))
            sc_all[b:b + 64] = torch.topk(fl, k2, dim=1)[0].mean(1).cpu().numpy()
    for nm, v in (("", sc), ("_all", sc_all)):
        out = {}
        for (k, j), s in zip(keys, v):
            out.setdefault(k, {})[str(j)] = round(float(s), 6)
        p = os.path.join(HERE, "inp_scores%s%s.json" % (tag, nm))
        json.dump(out, open(p, "w", encoding="utf-8"))
        print("→ %s（中位 %.4f、前 900 門檻 %.4f）" % (p, np.median(v), np.sort(v)[-900]), flush=True)
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")}, os.path.join(HERE, "runs", "inp_color%s.pt" % tag))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("src", __import__("ext_path").dev(r"D:\AICUP_ext\INP-Former_src\INP-Former-main")), int(o.get("epochs", 4)), int(o.get("seed", 1)), o.get("tag", ""))
