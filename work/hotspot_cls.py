# -*- coding: utf-8 -*-
"""hotspot 兩階段的第二階段：對每一片面板判斷是不是 hotspot。

hotspot 在標註上是「整片面板」，判斷依據是這片面板上有沒有比周圍明顯熱的區塊。
絕對亮度會隨場景、天候改變，所以每片面板的切圖都用「同一張圖所有面板的亮度中位數 / 標準差」
正規化，讓模型看的是相對溫度。

用法：
  python hotspot_cls.py train fold=0      用 GroupKFold 第 0 折驗證（看 AUC、最佳門檻）
  python hotspot_cls.py train fold=all    用全部資料訓練最終模型
  python hotspot_cls.py train fold=0 arch=convnext_tiny name=of0_cnx   換骨幹（resnet50 / convnext_tiny / efficientnet_b0 ...）
     其他參數：seed=N、epochs=N、lr=X（OneCycle 最高學習率，預設 1e-3）、crop=96x144（面板切圖大小）
輸出：runs/hotspot_cls_<fold>.pt
"""
import json, os, sys, glob, random
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "9_16_train_set", "train", "IR")
CROP_W, CROP_H = 64, 96          # 面板切圖大小；可用 set_crop() 改（例如 96x144）
MARGIN = 0.0                     # 切圖往外擴的比例（0.3 = 長寬各多 30%，包含鄰近面板的邊緣，提供溫度對比）


def set_crop(w, h):
    global CROP_W, CROP_H
    CROP_W, CROP_H = int(w), int(h)


def set_margin(m):
    global MARGIN
    MARGIN = float(m)


def read_gray(path):
    # 測試集有偽彩色 IR，先轉成和訓練集一致的灰階
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(normalize_ir(img), cv2.COLOR_BGR2GRAY)


def image_stats(gray, polys):
    """同一張圖內所有面板區域的亮度中位數與標準差。"""
    mask = np.zeros(gray.shape, np.uint8)
    for p in polys:
        cv2.fillPoly(mask, [np.asarray(p, np.int32)], 1)
    vals = gray[mask > 0]
    if vals.size < 100:
        vals = gray[gray > 10]
    return float(np.median(vals)), float(vals.std() + 1e-3)


def warp_panel(gray, poly):
    """把面板的最小外接矩形透視拉正成 CROP_W x CROP_H（長邊垂直）。"""
    rect = cv2.minAreaRect(np.asarray(poly, np.float32))
    if MARGIN:
        rect = (rect[0], (rect[1][0] * (1 + MARGIN), rect[1][1] * (1 + MARGIN)), rect[2])
    box = cv2.boxPoints(rect)
    # 依順時針排序，並讓第一條邊為短邊
    c = box.mean(0)
    box = box[np.argsort(np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0]))]
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, -1, axis=0)
    dst = np.float32([[0, 0], [CROP_W - 1, 0], [CROP_W - 1, CROP_H - 1], [0, CROP_H - 1]])
    M = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
    return cv2.warpPerspective(gray, M, (CROP_W, CROP_H), flags=cv2.INTER_LINEAR)


def make_input(gray, poly, med, std):
    crop = warp_panel(gray, poly).astype(np.float32)
    z = (crop - med) / std                       # 相對整張圖面板的亮度
    local = crop - np.median(crop)               # 面板內部的相對亮度（熱斑）
    local = local / (np.abs(local).max() + 1e-3)
    return np.stack([np.clip(z / 3, -3, 3), local, crop / 255.0]).astype(np.float32)


def load_dataset():
    default = (CROP_W, CROP_H) == (64, 96)
    cache = os.path.join(HERE, "hotspot_crops.npz" if default else "hotspot_crops_%dx%d.npz" % (CROP_W, CROP_H))
    if MARGIN:
        cache = cache.replace(".npz", "_m%02d.npz" % round(MARGIN * 100))
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["y"], d["ids"]
    X, y, ids = [], [], []
    for f in sorted(glob.glob(os.path.join(SRC, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        d = json.load(open(f, encoding="utf-8"))
        gray = read_gray(os.path.join(SRC, "image", i + ".jpg"))
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        med, std = image_stats(gray, [s["points"] for s in shapes])
        for s in shapes:
            X.append(make_input(gray, s["points"], med, std))
            y.append(1 if s["label"] == "hotspot" else 0)
            ids.append(i)
    X, y, ids = np.stack(X), np.array(y), np.array(ids)
    np.savez_compressed(cache, X=X, y=y, ids=ids)
    return X, y, ids


def build_model(arch="resnet18"):
    """分類器骨幹（都用 ImageNet 預訓練）：resnet18（預設）/ resnet50 / convnext_tiny / efficientnet_b0。"""
    M = torchvision.models
    if arch.startswith("timm:"):
        # timm 的模型（例如 timm:convnextv2_tiny.fcmae_ft_in22k_in1k），輸出 1 個 logit
        import timm
        m = timm.create_model(arch[5:], pretrained=True, num_classes=1)
        init = os.environ.get("HOTSPOT_INIT")   # 11/21：外部資料預訓練的骨幹（ism_pretrain.py）；預設不設 → 和原本相同
        if init:
            sd = torch.load(os.path.join(HERE, init) if not os.path.isabs(init) else init, map_location="cpu")
            miss, unexp = m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("head.fc")}, strict=False)
            print("HOTSPOT_INIT %s：載入 %d 個張量，缺 %s" % (init, len(sd), [k for k in miss if not k.startswith("head.fc")][:5]), flush=True)
        return m
    if arch == "resnet18":
        m = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif arch == "resnet50":
        m = M.resnet50(weights=M.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif arch == "convnext_tiny":
        m = M.convnext_tiny(weights=M.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 1)
    elif arch == "efficientnet_b0":
        m = M.efficientnet_b0(weights=M.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    elif arch == "convnext_small":
        m = M.convnext_small(weights=M.ConvNeXt_Small_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 1)
    elif arch == "swin_t":
        m = M.swin_t(weights=M.Swin_T_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, 1)
    elif arch == "regnet_y_1_6gf":
        m = M.regnet_y_1_6gf(weights=M.RegNet_Y_1_6GF_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, 1)
    else:
        raise ValueError(arch)
    return m


def arch_of(name):
    """權重檔旁的 <name>.arch 記錄「骨幹 [切圖寬 高]」；沒有就是 resnet18、64x96（舊模型）。"""
    p = os.path.join(HERE, "runs", "hotspot_cls_%s.arch" % name)
    parts = open(p).read().split() if os.path.exists(p) else ["resnet18"]
    return parts[0]


def crop_of(name):
    p = os.path.join(HERE, "runs", "hotspot_cls_%s.arch" % name)
    parts = open(p).read().split() if os.path.exists(p) else []
    return (int(parts[1]), int(parts[2])) if len(parts) >= 3 else (64, 96)


def margin_of(name):
    """.arch 第 4 欄是切圖外擴比例（舊模型沒有 = 0）。"""
    p = os.path.join(HERE, "runs", "hotspot_cls_%s.arch" % name)
    parts = open(p).read().split() if os.path.exists(p) else []
    return float(parts[3]) if len(parts) >= 4 else 0.0


AUG_EXTRA = os.environ.get("HOTSPOT_AUG", "")   # 額外增強：含 "blur"（遠拍模糊）、"shift"（面板框位移）


def augment(x):
    if random.random() < 0.5:
        x = x[:, :, ::-1]
    if random.random() < 0.5:
        x = x[:, ::-1, :]
    # 對比與亮度擾動（模擬不同天候、相機增益）
    x = x.copy()
    if "contrast" in AUG_EXTRA:
        # 更強的對比擾動（參考 contrast-invariant 單域泛化，KBS 2025）：圖內相對亮度範圍更大、原始灰階加 gamma
        x[0] = x[0] * random.uniform(0.5, 1.6) + random.uniform(-0.5, 0.5)
        x[2] = np.clip(x[2], 0, 1) ** random.uniform(0.6, 1.6) * random.uniform(0.6, 1.4)
    else:
        x[0] = x[0] * random.uniform(0.7, 1.3) + random.uniform(-0.3, 0.3)
        x[2] = x[2] * random.uniform(0.6, 1.4)
    if "blur" in AUG_EXTRA and random.random() < 0.5:
        # 遠拍模糊：彩色測試圖的面板只有約 30x40 像素，先縮小再放大回來
        h, w = x.shape[1:]
        s = random.uniform(0.35, 0.7)
        small = [cv2.resize(c, (max(4, int(w * s)), max(4, int(h * s))), interpolation=cv2.INTER_AREA) for c in x]
        x = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in small]).astype(np.float32)
    if "zoom" in AUG_EXTRA and random.random() < 0.5:
        # 縮放抖動：切圖內容放大 / 縮小 ±15%（模擬面板外框大小誤差），縮小時邊緣以複製填補
        h, w = x.shape[1:]
        s = random.uniform(0.85, 1.15)
        M = np.float32([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]])
        x = np.stack([cv2.warpAffine(c, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                      for c in x]).astype(np.float32)
    if "sharp" in AUG_EXTRA and random.random() < 0.5:
        # 銳化（unsharp mask）：讓模型不依賴特定清晰度；只動圖內相對亮度與原始灰階
        a = random.uniform(0.3, 1.0)
        for ch in (0, 2):
            x[ch] = x[ch] + a * (x[ch] - cv2.GaussianBlur(x[ch], (0, 0), 1.0))
    if "shift" in AUG_EXTRA and random.random() < 0.5:
        # 面板框位移：測試時的面板外框是 YOLO 預測的，不會完全準
        h, w = x.shape[1:]
        dx, dy = random.randint(-w // 10, w // 10), random.randint(-h // 10, h // 10)
        x = np.roll(x, (dy, dx), axis=(1, 2))
    return x


def auc(y, p):
    order = np.argsort(p)
    r = np.empty(len(p))
    r[order] = np.arange(len(p))
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * n0) if n1 and n0 else float("nan")


def train(fold, arch="resnet18", seed=0, name=None, epochs=12, lr=1e-3, wd=1e-4):
    """name：輸出 runs/hotspot_cls_<name>.pt（預設 <fold>）；另存 <name>.arch（骨幹、切圖大小、外擴比例）。"""
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    X, y, ids = load_dataset()
    if fold == "all":
        tr = np.ones(len(y), bool)
    else:
        val_ids = set(json.load(open(os.path.join(HERE, "folds.json")))[fold])
        tr = np.array([i not in val_ids for i in ids])
    va = ~tr
    print("train %d (hotspot %d) / val %d (hotspot %d)  arch=%s seed=%d"
          % (tr.sum(), y[tr].sum(), va.sum(), y[va].sum(), arch, seed))
    model = fit(X, y, tr, va, EPOCHS=epochs, arch=arch, seed=seed, lr=lr, wd=wd)
    name = name or fold
    torch.save(model.state_dict(), os.path.join(HERE, "runs", "hotspot_cls_%s.pt" % name))
    names = [name]
    if getattr(model, "_avg", None):
        # EMA / SWA 另存：of0_lsxema_s0 → of0_lsxemaE_s0（EMA）、of0_lsxemaW_s0（SWA），gray_val 用 tag lsxemaE_s0 等讀
        base, sep, sfx = name.rpartition("_s")
        for c, W in model._avg.items():
            if W is None:
                continue
            nm = (base + c + sep + sfx) if sep else (name + "_" + c)
            sd = model.state_dict(); sd.update({k: w.to(sd[k].dtype) for k, w in W.items()})
            torch.save(sd, os.path.join(HERE, "runs", "hotspot_cls_%s.pt" % nm)); names.append(nm)
    if arch != "resnet18" or (CROP_W, CROP_H) != (64, 96) or MARGIN:
        for nm in names:
            open(os.path.join(HERE, "runs", "hotspot_cls_%s.arch" % nm), "w").write(
                "%s %d %d %g" % (arch, CROP_W, CROP_H, MARGIN))


def make_loss(name, pos_w):
    """不平衡分類的其他損失（11/10，環境變數 HOTSPOT_LOSS；預設 bce 不經過這裡）。過採樣照舊。
    focal：sigmoid focal loss，γ=2、α=0.5（不額外偏重正樣本，乘 2 讓尺度接近 BCE）。
    asl：Asymmetric Loss（Ridnik 2021），γ+=0、γ−=4、負樣本機率位移 0.05（太難的負樣本視為可能標錯）。
    poly：Poly-1（Leng 2022）= 帶 pos_weight 的 BCE + 1·(1 − p_t)。
    ls：標籤平滑 0.1 的 BCE（帶 pos_weight）。"""
    import torch.nn.functional as F
    eps = 1e-8

    def focal(z, t):
        ce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
        p = torch.sigmoid(z); pt = p * t + (1 - p) * (1 - t)
        return (2 * 0.5 * (1 - pt) ** 2 * ce).mean()

    def asl(z, t):
        p = torch.sigmoid(z); pn = (1 - p + 0.05).clamp(max=1)
        lp = t * torch.log(p.clamp(min=eps)); ln = (1 - t) * torch.log(pn.clamp(min=eps))
        pt = p * t + pn * (1 - t); g = 0 * t + 4 * (1 - t)
        return (-(lp + ln) * (1 - pt) ** g).mean()

    def poly(z, t):
        ce = F.binary_cross_entropy_with_logits(z, t, pos_weight=pos_w, reduction="none")
        p = torch.sigmoid(z); pt = p * t + (1 - p) * (1 - t)
        return (ce + (1 - pt)).mean()

    def ls(z, t):
        return F.binary_cross_entropy_with_logits(z, t * 0.9 + 0.05, pos_weight=pos_w)
    return {"focal": focal, "asl": asl, "poly": poly, "ls": ls}[name]


def fit(X, y, tr, va=None, EPOCHS=12, arch="resnet18", seed=0, lr=1e-3, wd=1e-4):
    """在 X[tr] 上訓練一個分類器；給 va 時每個 epoch 印出驗證 AUC / 最佳 F1。lr：OneCycle 的最高學習率；wd：weight decay。"""
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    va = va if va is not None else np.zeros(len(y), bool)
    dev = "cuda"
    model = build_model(arch).to(dev)
    if os.environ.get("HOTSPOT_OPT") == "sgd":
        # 參考論文（陳嵩樺 2022）：小資料 IR 分類 SGD 比 Adam 穩定 → 可用環境變數 HOTSPOT_OPT=sgd 比較
        opt = torch.optim.SGD(model.parameters(), lr=lr * 0.3, momentum=0.9, nesterov=True, weight_decay=wd)
    elif os.environ.get("HOTSPOT_OPT") == "radam":
        # RAdam：修正 Adam 前期二階動量估計不準（等於內建 warmup）；decoupled_weight_decay = AdamW 式的權重衰減
        opt = torch.optim.RAdam(model.parameters(), lr=lr * 0.3, weight_decay=wd, decoupled_weight_decay=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=int(EPOCHS * (tr.sum() // 128 + 1)))
    # 正負樣本約 1:60，正樣本加權並在每個 batch 過採樣
    pos_w = torch.tensor([(y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1) / 4], device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    if os.environ.get("HOTSPOT_LOSS", "bce") != "bce":
        lossf = make_loss(os.environ["HOTSPOT_LOSS"], pos_w)
    tr_idx = np.where(tr)[0]
    # 過採樣倍數（hotspot : 正常），可用環境變數 HOTSPOT_OVERSAMPLE 調整
    weights = np.where(y[tr_idx] == 1, float(os.environ.get("HOTSPOT_OVERSAMPLE", 8.0)), 1.0)
    weights /= weights.sum()
    # 11/13 權重平均（RARE-VISION MINDH Lab：EMA 0.999 做所有推論；NTIRE 2026 SiGMoid EMA、YuFans SWA）：
    # HOTSPOT_EMA > 0 時另外記 EMA 與最後 1/3 輪的 SWA，train() 另存兩個檔；回傳的模型與訓練過程完全不變。
    ema_d = float(os.environ.get("HOTSPOT_EMA", 0)); gstep = 0
    if ema_d > 0:
        sd0 = model.state_dict()
        ek = [k for k, v in sd0.items() if v.dtype.is_floating_point]
        cur = [sd0[k] for k in ek]
        ema = [c.detach().float().clone() for c in cur]
        swa, nswa = None, 0
    for ep in range(EPOCHS):
        model.train()
        order = np.random.choice(tr_idx, size=len(tr_idx), p=weights)
        tot = 0
        for b in range(0, len(order), 128):
            idx = order[b:b + 128]
            xb = torch.from_numpy(np.stack([augment(X[i]) for i in idx])).to(dev)
            yb = torch.from_numpy(y[idx].astype(np.float32)).to(dev)
            loss = lossf(model(xb).squeeze(1), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
            if ema_d > 0:
                with torch.no_grad():
                    d = min(ema_d, (1 + gstep) / (10 + gstep)); gstep += 1
                    torch._foreach_lerp_(ema, [c.float() for c in cur], 1 - d)
        if ema_d > 0 and ep >= EPOCHS - max(1, EPOCHS // 3):
            with torch.no_grad():
                nswa += 1
                if swa is None:
                    swa = [c.detach().float().clone() for c in cur]
                else:
                    torch._foreach_lerp_(swa, [c.float() for c in cur], 1.0 / nswa)
        msg = "epoch %d loss %.4f" % (ep + 1, tot / len(order))
        if va.any():
            p = predict(model, X[va])
            yv = y[va]
            best = max(((2 * ((p >= t) & (yv == 1)).sum() /
                         max((p >= t).sum() + (yv == 1).sum(), 1)), t) for t in np.arange(0.05, 1, 0.05))
            msg += "  val AUC %.4f  best F1 %.3f @ %.2f" % (auc(yv, p), best[0], best[1])
        print(msg, flush=True)
    if ema_d > 0:
        model._avg = {"E": dict(zip(ek, ema)), "W": dict(zip(ek, swa)) if swa is not None else None}
    return model


@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    out = []
    # HOTSPOT_TTA=1：原圖 + 左右 / 上下 / 上下左右翻轉四種平均（訓練增強本來就有這兩種翻轉）
    flips = [[], [-1], [-2], [-1, -2]] if os.environ.get("HOTSPOT_TTA") == "1" else [[]]
    for b in range(0, len(X), bs):
        xb = torch.from_numpy(X[b:b + bs]).to(next(model.parameters()).device)
        out.append(np.mean([torch.sigmoid(model(torch.flip(xb, f) if f else xb).squeeze(1)).cpu().numpy()
                            for f in flips], 0))
    return np.concatenate(out) if out else np.zeros(0)


def load_classifier(fold="all"):
    """載入分類器，並把切圖大小設成該模型訓練時的大小（make_input 會用到）。"""
    set_crop(*crop_of(fold))
    set_margin(margin_of(fold))
    m = build_model(arch_of(fold))
    m.load_state_dict(torch.load(os.path.join(HERE, "runs", "hotspot_cls_%s.pt" % fold), map_location="cpu"))
    return m.to("cuda" if torch.cuda.is_available() else "cpu").eval()


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    if "crop" in opts:
        set_crop(*opts["crop"].split("x"))
    if "margin" in opts:
        set_margin(opts["margin"])
    if sys.argv[1] == "train":
        train(opts.get("fold", "0"), opts.get("arch", "resnet18"), int(opts.get("seed", 0)), opts.get("name"),
              int(opts.get("epochs", 12)), float(opts.get("lr", 1e-3)), float(opts.get("wd", 1e-4)))
