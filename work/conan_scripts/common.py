# -*- coding: utf-8 -*-
"""遠端 CONAN（RTX A6000 48 GB）DINOv3 大模型實驗的共用函式（11/25 晚）。
特徵抽取完全照本機 work/dino3_probe.py 的 feats() 與 work/dino3_self.py 的 rgb_feats()；
擾動照本機 work/hotspot_cls.py 的 augment（AUG_EXTRA = blur,shift,contrast,zoom,sharp）與 work/train_pdg.py 的 augment_view。
資料：data/bundle.npz（本機 work/export_remote.py 產生；不含排行榜已知集）。
"""
import json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # /mnt/aicup2026/conan太陽面板
DATA = os.path.join(BASE, "data", "bundle.npz")
RES = os.path.join(BASE, "results")
FEAT = "/root/conan太陽面板/feats"                                       # 特徵快取放本機硬碟（快）
os.environ.setdefault("HF_HOME", "/root/conan太陽面板/hf_cache")
NAMES = {"vitb": "vit_base_patch16_dinov3.lvd1689m", "vitl": "vit_large_patch16_dinov3.lvd1689m",
         "vith": "vit_huge_plus_patch16_dinov3.lvd1689m", "vit7b": "vit_7b_patch16_dinov3.lvd1689m"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BATCH, CONS_W = 64, 0.08                      # train_pdg.py
AUG_EXTRA = "blur,shift,contrast,zoom,sharp"  # lpft_dino3.setup()


def load_bundle(*keys):
    z = np.load(DATA, allow_pickle=False)
    return {k: z[k] for k in (keys or z.files)}


def make_model(arch):
    import timm
    m = timm.create_model(NAMES[arch], pretrained=True, num_classes=0)
    if arch == "vit7b":
        m = m.to(torch.bfloat16)               # 7B：bf16 權重（約 13 GB）
    return m.cuda().eval()


def feats(model, X, dev="cuda", bs=256):
    """= dino3_probe.feats（ViT 分支）：灰階通道放大 2 倍 → CLS、patch 平均、patch 最大、最熱 patch + 4 個亮度純量 ×10。"""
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
            npre = model.num_prefix_tokens
            cls, pt = t[:, 0], t[:, npre:]
            heat = F.avg_pool2d(F.interpolate(g, scale_factor=2, mode="bilinear", align_corners=False), 16).flatten(1)
            hot = pt[torch.arange(len(pt)), heat.argmax(1)]
            f = torch.cat([cls, pt.mean(1), pt.amax(1), hot], 1)
            sc = torch.stack([x[:, 0].mean((1, 2)), x[:, 0].amax((1, 2)), x[:, 1].amax((1, 2)),
                              torch.quantile(x[:, 1].flatten(1), 0.98, dim=1)], 1)
            out.append(torch.cat([f, sc * 10], 1).cpu().numpy())
    return np.concatenate(out)


def rgb_feats(model, X, bs=128):
    """= dino3_self.rgb_feats：RGB 切圖放大到 224 → CLS、面板內部 patch 平均 / 最大、全部 patch 平均。"""
    out = []
    with torch.no_grad():
        for b in range(0, len(X), bs):
            x = torch.from_numpy(X[b:b + bs]).cuda().permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - MEAN.cuda()) / STD.cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                t = model.forward_features(x).float()
            pt = t[:, model.num_prefix_tokens:]
            side = int(round(pt.shape[1] ** 0.5)); g = pt.view(len(pt), side, side, -1)
            a = int(round(side * 0.115)); inner = g[:, a:side - a, a:side - a].flatten(1, 2)
            out.append(torch.cat([t[:, 0], inner.mean(1), inner.amax(1), pt.mean(1)], 1).cpu().numpy())
    return np.concatenate(out)


def all_feats(arch, need_rgb=True):
    """Fg、Fc（訓練兩視角）、Ft（彩色測試灰階）、Fr（彩色測試 RGB）；快取 feats/<arch>.npz（float32）。"""
    os.makedirs(FEAT, exist_ok=True)
    path = os.path.join(FEAT, "%s.npz" % arch)
    if os.path.exists(path):
        z = np.load(path); return {k: z[k] for k in z.files}
    d = load_bundle("Xg", "Xc", "Xt", "Xrgb")
    t0 = time.time(); m = make_model(arch)
    bs = 64 if arch == "vit7b" else 256
    out = {}
    for k, src in (("Fg", "Xg"), ("Fc", "Xc"), ("Ft", "Xt")):
        out[k] = feats(m, d[src], bs=bs); print("%s %s %s（%.0f s）" % (arch, k, out[k].shape, time.time() - t0), flush=True)
    if need_rgb:
        out["Fr"] = rgb_feats(m, d["Xrgb"], bs=bs // 2); print("%s Fr %s（%.0f s）" % (arch, out["Fr"].shape, time.time() - t0), flush=True)
    np.savez(path, **out)
    del m; torch.cuda.empty_cache()
    return out


def to_json(tkeys, p, path):
    out = {}
    for key, s in zip(tkeys, p):
        k, j = str(key).rsplit("|", 1)
        out.setdefault(k, {})[j] = round(float(s), 6)
    json.dump(out, open(path, "w", encoding="utf-8"))
    return sum(len(v) for v in out.values())


# ---------- 擾動（照本機 hotspot_cls.augment + train_pdg.augment_view） ----------
def augment(x):
    import cv2
    if random.random() < 0.5:
        x = x[:, :, ::-1]
    if random.random() < 0.5:
        x = x[:, ::-1, :]
    x = x.copy()
    if "contrast" in AUG_EXTRA:
        x[0] = x[0] * random.uniform(0.5, 1.6) + random.uniform(-0.5, 0.5)
        x[2] = np.clip(x[2], 0, 1) ** random.uniform(0.6, 1.6) * random.uniform(0.6, 1.4)
    else:
        x[0] = x[0] * random.uniform(0.7, 1.3) + random.uniform(-0.3, 0.3)
        x[2] = x[2] * random.uniform(0.6, 1.4)
    if "blur" in AUG_EXTRA and random.random() < 0.5:
        h, w = x.shape[1:]
        s = random.uniform(0.35, 0.7)
        small = [cv2.resize(c, (max(4, int(w * s)), max(4, int(h * s))), interpolation=cv2.INTER_AREA) for c in x]
        x = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in small]).astype(np.float32)
    if "zoom" in AUG_EXTRA and random.random() < 0.5:
        h, w = x.shape[1:]
        s = random.uniform(0.85, 1.15)
        M = np.float32([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]])
        x = np.stack([cv2.warpAffine(c, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                      for c in x]).astype(np.float32)
    if "sharp" in AUG_EXTRA and random.random() < 0.5:
        a = random.uniform(0.3, 1.0)
        for ch in (0, 2):
            x[ch] = x[ch] + a * (x[ch] - cv2.GaussianBlur(x[ch], (0, 0), 1.0))
    if "shift" in AUG_EXTRA and random.random() < 0.5:
        h, w = x.shape[1:]
        dx, dy = random.randint(-w // 10, w // 10), random.randint(-h // 10, h // 10)
        x = np.roll(x, (dy, dx), axis=(1, 2))
    return x


def augment_view(x):
    x = augment(x.astype(np.float32, copy=False))
    if random.random() < 0.80:
        mapped = np.power(np.clip(x[2], 0.0, 1.0), random.uniform(0.65, 1.55))
        x[2] = mapped
        local = mapped - float(np.median(mapped))
        x[1] = local / (np.abs(local).max() + 1e-3)
    if random.random() < 0.35:
        x[0] += np.random.normal(0, random.uniform(0.005, 0.04), x[0].shape).astype(np.float32)
        x[1] += np.random.normal(0, random.uniform(0.005, 0.03), x[1].shape).astype(np.float32)
    return np.clip(x, -3.0, 3.0).astype(np.float32, copy=False)
