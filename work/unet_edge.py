# -*- coding: utf-8 -*-
"""UNet++ 面板邊界模型（EO）：讓 YOLO 外框「貼到學出來的面板邊」。

背景（10/20）：EO fold 0 切塊後漏抓已補齊（99.75%），剩下誤差是外框位置（配對 IoU 平均 0.926）；
直接用影像亮度 / 梯度貼邊會被電池片格線吸走（TIoU 0.908 → 0.73～0.88）→ 需要學出「哪條線才是面板邊」。
參考：Kozák 等 2025（arXiv 2510.04840）YOLO 分實例 + U-Net 精準邊界的融合；UNet++（巢狀密集跳躍連接）。
模型：timm convnext_tiny.fb_in22k（本機已快取，features_only，stride 4/8/16/32）+ UNet++ 解碼器，
輸出 2 通道：面板邊界（GT 多邊形邊線，原始解析度粗 3 px）、面板內部（多邊形內縮 2 px）。
訓練：原始解析度隨機 512×512 切塊 + 翻轉 / 90 度旋轉，BCE + Dice，AdamW lr 3e-4 cosine，AMP；
每 500 步在驗證影像上算邊界 Dice（看過擬合）。
用法：python unet_edge.py train [fold=0|all] [steps=4000] [bs=4] [name=edge_f0]
      python unet_edge.py predict [name=edge_f0] [fold=0]   → work/edge_maps_<name>/<id>.png（邊界機率 ×255）
"""
import json, os, sys, glob, random, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(os.path.dirname(HERE), "9_16_train_set", "train", "EO")


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNetPP(nn.Module):
    """UNet++：X[i][j] = conv(concat(X[i][0..j-1], up(X[i+1][j-1])))；i = 編碼層級（stride 4·2^i），j = 巢狀深度。"""
    def __init__(self, enc="convnext_tiny.fb_in22k", out_ch=2, dch=(64, 96, 192, 384)):
        super().__init__()
        import timm
        self.enc = timm.create_model(enc, pretrained=True, features_only=True)
        ech = self.enc.feature_info.channels()          # 96, 192, 384, 768
        self.red = nn.ModuleList([nn.Conv2d(c, d, 1) for c, d in zip(ech, dch)])
        self.L = len(dch)
        self.nodes = nn.ModuleDict()
        for j in range(1, self.L):
            for i in range(self.L - j):
                cin = dch[i] * j + dch[i + 1]
                self.nodes["%d_%d" % (i, j)] = conv_block(cin, dch[i])
        self.head = nn.Sequential(conv_block(dch[0], 32), nn.Conv2d(32, out_ch, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        f = self.enc(x)
        X = {(i, 0): self.red[i](f[i]) for i in range(self.L)}
        for j in range(1, self.L):
            for i in range(self.L - j):
                up = F.interpolate(X[(i + 1, j - 1)], size=X[(i, 0)].shape[-2:], mode="bilinear", align_corners=False)
                X[(i, j)] = self.nodes["%d_%d" % (i, j)](torch.cat([X[(i, k)] for k in range(j)] + [up], 1))
        out = self.head(X[(0, self.L - 1)])
        return F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)


def read(path, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, np.uint8), flag)


def targets(i, shape):
    d = json.load(open(os.path.join(TRAIN, "label", i + ".json"), encoding="utf-8"))
    edge = np.zeros(shape[:2], np.uint8); inner = np.zeros(shape[:2], np.uint8)
    for s in d["shapes"]:
        if len(s["points"]) < 3:
            continue
        p = np.round(np.asarray(s["points"], np.float32)).astype(np.int32)
        cv2.polylines(edge, [p], True, 1, 3)
        m = np.zeros(shape[:2], np.uint8); cv2.fillPoly(m, [p], 1)
        inner |= cv2.erode(m, np.ones((5, 5), np.uint8))
    return edge, inner


def split_ids(fold):
    ids = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(TRAIN, "label", "*.json")))
    if fold == "all":
        return ids, []
    va = set(json.load(open(os.path.join(HERE, "folds.json")))[fold])
    return [i for i in ids if i not in va], [i for i in ids if i in va]


MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255; STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def to_tensor(img_bgr):
    x = (img_bgr[..., ::-1].astype(np.float32) - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def load_set(ids):
    data = []
    for i in ids:
        img = read(os.path.join(TRAIN, "image", i + ".jpg"))
        e, n = targets(i, img.shape)
        data.append((img, e, n))
    return data


def sample(data, size=512):
    img, e, n = random.choice(data)
    H, W = img.shape[:2]
    y0, x0 = random.randint(0, max(0, H - size)), random.randint(0, max(0, W - size))
    a, b, c = img[y0:y0 + size, x0:x0 + size], e[y0:y0 + size, x0:x0 + size], n[y0:y0 + size, x0:x0 + size]
    k = random.randint(0, 3)
    a, b, c = np.rot90(a, k), np.rot90(b, k), np.rot90(c, k)
    if random.random() < 0.5:
        a, b, c = a[:, ::-1], b[:, ::-1], c[:, ::-1]
    a = np.ascontiguousarray(a).astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20)
    a = np.clip(a, 0, 255).astype(np.uint8)
    return to_tensor(a), torch.from_numpy(np.stack([b, c]).astype(np.float32).copy())


def dice_loss(logit, t):
    p = torch.sigmoid(logit)
    inter = (p * t).sum((2, 3)); s = p.sum((2, 3)) + t.sum((2, 3))
    return (1 - (2 * inter + 1) / (s + 1)).mean()


@torch.no_grad()
def predict_full(model, img):
    H, W = img.shape[:2]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    x = to_tensor(cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT))[None].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        out = torch.sigmoid(model(x)).float()
    return out[0, :, :H, :W].cpu().numpy()


def train(fold="0", steps=4000, bs=4, name="edge_f0"):
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    tr, va = split_ids(fold)
    data = load_set(tr)
    vdata = load_set(va[::max(1, len(va) // 20)]) if va else []
    print("訓練影像 %d、驗證影像 %d" % (len(data), len(vdata)), flush=True)
    model = UNetPP().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    posw = torch.tensor([8.0, 1.0], device="cuda").view(1, 2, 1, 1)
    t0, tot = time.time(), 0
    for step in range(1, steps + 1):
        model.train()
        xs, ys = zip(*[sample(data) for _ in range(bs)])
        x, y = torch.stack(xs).cuda(), torch.stack(ys).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(x)
        o = o.float()
        loss = F.binary_cross_entropy_with_logits(o, y, pos_weight=posw) + dice_loss(o[:, :1], y[:, :1])
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tot += loss.item()
        if step % 500 == 0:
            msg = "step %d  train loss %.4f  %.0fs" % (step, tot / 500, time.time() - t0)
            tot = 0
            if vdata:
                model.eval()
                ds, vl = [], []
                for img, e, n in vdata:
                    p = predict_full(model, img)
                    inter = (p[0] * e).sum(); ds.append(2 * inter / (p[0].sum() + e.sum() + 1e-6))
                    pt = torch.from_numpy(np.clip(p, 1e-4, 1 - 1e-4)); tt = torch.from_numpy(np.stack([e, n]).astype(np.float32))
                    vl.append(F.binary_cross_entropy(pt, tt).item())
                msg += "  val BCE %.4f  val 邊界 Dice %.4f" % (np.mean(vl), np.mean(ds))
            print(msg, flush=True)
            torch.save(model.state_dict(), os.path.join(HERE, "runs", "%s.pt" % name))


def predict(name="edge_f0", fold="0", test=False):
    model = UNetPP().cuda().eval()
    model.load_state_dict(torch.load(os.path.join(HERE, "runs", "%s.pt" % name), map_location="cuda"))
    out = os.path.join(HERE, "edge_maps_%s%s" % (name, "_test" if test else ""))
    os.makedirs(out, exist_ok=True)
    if test:
        paths = sorted(glob.glob(os.path.join(os.path.dirname(HERE), "9_30_test_set", "test", "EO", "image", "*.jpg")))
    else:
        _, va = split_ids(fold)
        paths = [os.path.join(TRAIN, "image", i + ".jpg") for i in va]
    os.makedirs(out + "_inner", exist_ok=True)
    for p in paths:
        e = predict_full(model, read(p))
        stem = os.path.splitext(os.path.basename(p))[0] + ".png"
        cv2.imencode(".png", (e[0] * 255).astype(np.uint8))[1].tofile(os.path.join(out, stem))
        cv2.imencode(".png", (e[1] * 255).astype(np.uint8))[1].tofile(os.path.join(out + "_inner", stem))   # 面板內部（GT 內縮 2 px）
    print("邊界圖 %d 張 → %s" % (len(paths), out))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "train":
        train(o.get("fold", "0"), int(o.get("steps", 4000)), int(o.get("bs", 4)), o.get("name", "edge_f0"))
    else:
        predict(o.get("name", "edge_f0"), o.get("fold", "0"), o.get("test") == "1")
