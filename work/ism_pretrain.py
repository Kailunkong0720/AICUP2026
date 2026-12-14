# -*- coding: utf-8 -*-
"""hotspot 分類器的外部資料預訓練（11/21，使用者同意下載 InfraredSolarModules）。
資料：external_data/InfraredSolarModules（Raptor Maps，MIT；20,000 張 24×40 紅外線面板，12 類：單格 / 多格熱點、二極體、整片發熱、遮蔭…）。
輸入和 hotspot_cls.make_input 相同的三通道（切圖 64×96、長邊垂直）：
  z = (切圖 − 資料集面板亮度中位) / 資料集標準差（外部資料沒有「整張圖」，用整個資料集近似）、面板內部相對亮度、亮度 / 255。
模型：和正式灰階分類器同骨幹 timm convnext_tiny.fb_in22k_ft_in1k（ImageNet 預訓練），12 類交叉熵，AdamW lr 1e-4、8 輪、批次 128、
種子 0；10% 分層留出看 loss / 準確率（記錄過擬合）。輸出骨幹權重 runs/ism_convnext_tiny.pt（不含分類頭），
給 hotspot_cls.py 用 HOTSPOT_INIT=runs/ism_convnext_tiny.pt 當起始權重。
用法：python ism_pretrain.py [epochs=8] [out=ism_convnext_tiny.pt]
      python ism_pretrain.py blend=0.5 out=ism_blend50.pt [src=ism_convnext_tiny.pt]   （權重內插，11/19 保住近拍的變體）
"""
import json, os, random, sys
import numpy as np
import cv2
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "external_data", "InfraredSolarModules", "InfraredSolarModules")
W, H = 64, 96


def load():
    meta = json.load(open(os.path.join(DATA, "module_metadata.json"), encoding="utf-8"))
    keys = sorted(meta, key=lambda k: int(k))
    classes = sorted({meta[k]["anomaly_class"] for k in keys})
    crops, y = [], []
    for k in keys:
        g = cv2.imdecode(np.fromfile(os.path.join(DATA, meta[k]["image_filepath"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g.shape[0] < g.shape[1]:
            g = g.T
        crops.append(cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32))
        y.append(classes.index(meta[k]["anomaly_class"]))
    crops = np.stack(crops); y = np.array(y)
    med = float(np.median([np.median(c) for c in crops])); std = float(np.median([c.std() for c in crops]) + 1e-3)
    X = []
    for c in crops:
        z = (c - med) / std
        local = c - np.median(c); local = local / (np.abs(local).max() + 1e-3)
        X.append(np.stack([np.clip(z / 3, -3, 3), local, c / 255.0]))
    return np.stack(X).astype(np.float32), y, classes


def main(epochs, out_name="ism_convnext_tiny.pt"):
    import timm
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    X, y, classes = load()
    rng = np.random.RandomState(0)
    va = np.zeros(len(y), bool)
    for c in range(len(classes)):
        idx = np.where(y == c)[0]; rng.shuffle(idx); va[idx[: max(1, len(idx) // 10)]] = True
    tr = ~va
    print("InfraredSolarModules：%d 張、%d 類 %s；訓練 %d / 留出 %d" % (len(y), len(classes), classes, tr.sum(), va.sum()), flush=True)
    dev = "cuda"
    model = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    steps = epochs * int(np.ceil(tr.sum() / 128))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=steps, pct_start=0.1)
    cnt = np.bincount(y[tr], minlength=len(classes)); wcls = torch.tensor((cnt.sum() / cnt) ** 0.5 / ((cnt.sum() / cnt) ** 0.5).mean(), dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=wcls)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    tri = np.where(tr)[0]; vai = np.where(va)[0]
    for ep in range(epochs):
        model.train(); rng.shuffle(tri); tl = 0
        for b in range(0, len(tri), 128):
            ii = tri[b:b + 128]
            xb = Xt[ii].to(dev); yb = yt[ii].to(dev)
            if rng.rand() < 0.5:
                xb = xb.flip(3)
            if rng.rand() < 0.5:
                xb = xb.flip(2)
            loss = lossf(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tl += loss.item() * len(ii)
        model.eval(); vl = 0; corr = 0
        with torch.no_grad():
            for b in range(0, len(vai), 256):
                ii = vai[b:b + 256]; out = model(Xt[ii].to(dev))
                vl += lossf(out, yt[ii].to(dev)).item() * len(ii); corr += (out.argmax(1).cpu() == yt[ii]).sum().item()
        print("epoch %d  train loss %.4f  val loss %.4f  val acc %.4f" % (ep + 1, tl / len(tri), vl / len(vai), corr / len(vai)), flush=True)
    sd = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("head.fc")}
    torch.save(sd, os.path.join(HERE, "runs", out_name))
    print("→ runs/%s（不含分類頭，%d 個張量）" % (out_name, len(sd)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    if "blend" in o:
        # 權重內插：ImageNet 骨幹 ×(1−a) + ISM 骨幹 ×a（a = blend），存成另一個起始權重
        import timm
        a = float(o["blend"]); base = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=1).state_dict()
        ism = torch.load(os.path.join(HERE, "runs", o.get("src", "ism_convnext_tiny.pt")), map_location="cpu")
        sd = {k: ((1 - a) * base[k].float() + a * v.float()).to(v.dtype) if k in base and base[k].shape == v.shape and v.dtype.is_floating_point else v
              for k, v in ism.items()}
        torch.save(sd, os.path.join(HERE, "runs", o["out"])); print("blend %.2f → runs/%s" % (a, o["out"]))
    else:
        main(int(o.get("epochs", 8)), o.get("out", "ism_convnext_tiny.pt"))
