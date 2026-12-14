# -*- coding: utf-8 -*-
"""學習式四角點修正（10/29）：讓每片面板外框更貼近 GT 的四點四邊形。
solar_gap.py 的拆解：solar_panel 的損失幾乎全是外框幾何（漏抓 / 誤報 ≈ 0），外框完美可多拿 EO +0.047、IR 密集 +0.094。

做法：以起始外框的最小外接矩形為座標框（u 軸接近水平、v 軸朝下），四周各留 30%，轉正裁成 S×S；
ConvNeXt-Tiny（stride 4/8/16 特徵合併）輸出 4 張熱圖，soft-argmax 得到 GT 四個角（左上、右上、右下、左下）在座標框中的位置。
訓練：非驗證圖的 GT 四邊形，隨機縮放 / 長寬 / 旋轉 / 位移 / 角點雜訊當起始框，學把它拉回 GT（亮度、對比、模糊、鏡射增強）。
用法：
  python quad_refine.py train mod=EO|IR [excl=G02,...] [tag=] [ep=30] [seed=0]   → runs/quad_<mod><tag>.pt、.log
  python quad_refine.py val mod=EO|IR [tag=]                                      → 104 張留出驗證圖、正式流程輸出上的 F1 前後比較
"""
import os, sys, json, math, time, csv, itertools, pickle, collections
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TRAIN = os.path.join(ROOT, "9_16_train_set", "train")
DEV = "cuda" if torch.cuda.is_available() else "cpu"   # 推論裝置：沒有 NVIDIA GPU 的電腦也能重現（較慢）
S = int(os.environ.get("QR_S", 128))      # 裁切邊長；非 128 的模型 tag 要含 _s<邊長>（load_net 依 tag 設定）
MARGIN = 0.3
K = 1 + 2 * MARGIN
DECODE_WIN = int(os.environ.get("QR_WIN", 0))   # 0 = 全圖重心（訓練與正式檔用的）；r > 0 = 只在最高峰 ±r 格內取重心（推論實驗）
CANON = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]], np.float32)
PERMS = [list(p) for p in itertools.permutations(range(4))]
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def frame(pts):
    """起始外框 → 座標框 (c, u, v)：最小外接矩形中心、接近水平的邊 u（朝右）、另一邊 v（朝下）。"""
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(pts, np.float32))).astype(np.float64)
    c = box.mean(0)
    e1, e2 = box[1] - box[0], box[3] - box[0]
    if abs(e1[0]) / (np.linalg.norm(e1) + 1e-9) >= abs(e2[0]) / (np.linalg.norm(e2) + 1e-9):
        u, v = e1, e2
    else:
        u, v = e2, e1
    if u[0] < 0:
        u = -u
    if v[1] < 0:
        v = -v
    return c, u, v


def warp(img, c, u, v, s=None):
    S_ = s or S
    a = K / S_
    c0 = c - 0.5 * K * (u + v) + 0.5 * a * (u + v)
    M = np.array([[a * u[0], a * v[0], c0[0]], [a * u[1], a * v[1], c0[1]]], np.float64)
    return cv2.warpAffine(img, M, (S_, S_), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)


def to_ab(P, c, u, v):
    A = np.stack([u, v], 1)
    return np.linalg.solve(A, (np.asarray(P, np.float64) - c).T).T      # (α, β)


def from_ab(ab, c, u, v):
    return c + ab[:, :1] * u + ab[:, 1:] * v


def order_target(ab):
    best = min(PERMS, key=lambda p: np.abs(ab[p] - CANON).sum())
    return ab[best]


# ------------------------------------------------------------------ 模型
class Net(nn.Module):
    def __init__(self, pretrained=True, arch="convnext_tiny.fb_in22k_ft_in1k", drop_path=0.0, sem=False):
        super().__init__()
        import timm
        # 11/12 Noisy Student：drop_path > 0 時骨幹加隨機深度（只在訓練時作用、沒有參數；預設 0 = 舊行為）
        kw = {"drop_path_rate": drop_path} if drop_path > 0 else {}
        # 全部取 stride 4/8/16；EfficientNet 的第 0 層是 stride 2，要往後取一層
        self.b = timm.create_model(arch, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3) if "efficientnet" in arch else (0, 1, 2), **kw)
        ch = self.b.feature_info.channels()
        self.l = nn.ModuleList([nn.Conv2d(c, 96, 1) for c in ch])
        self.head = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1), nn.GELU(), nn.Conv2d(96, 96, 3, padding=1), nn.GELU(), nn.Conv2d(96, 4, 1))
        # 11/13 SGCR 式語義分支（RDNet-SGCR, LoViF 2026 / ECCV：凍結 DINOv2 語義特徵經零初始化轉接層注入）：
        # 凍結 DINOv2-base（本機 models/dinov2-base，不需下載）的區塊特徵 → 零初始化 1x1 卷積 → 加到 stride-4 融合特徵。
        # 一開始輸出和純 ConvNeXt 完全相同，語義只在有幫助時才被學進來。只有 tag 含 "dino" 的模型會開（預設關 = 舊行為）。
        self.sem = None
        if sem:
            from transformers import AutoModel
            self.sem = AutoModel.from_pretrained(os.path.join(ROOT, "models", "dinov2-base"))
            self.sem.requires_grad_(False).eval()
            self.sem_ad = nn.Conv2d(self.sem.config.hidden_size, 96, 1)
            nn.init.zeros_(self.sem_ad.weight); nn.init.zeros_(self.sem_ad.bias)

    def train(self, mode=True):
        super().train(mode)
        if self.sem is not None:
            self.sem.eval()          # 凍結分支永遠用推論模式
        return self

    def forward(self, x):
        f = self.b(x)
        sz = f[0].shape[-2:]
        y = sum(F.interpolate(l(t), size=sz, mode="bilinear", align_corners=False) if i else l(t) for i, (l, t) in enumerate(zip(self.l, f)))
        if self.sem is not None:
            with torch.no_grad():
                xs = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)   # 16x16 個 14px 區塊
                t = self.sem(pixel_values=xs).last_hidden_state[:, 1:]
                B_, N_, C_ = t.shape; g_ = int(round(N_ ** 0.5))
                t = t.transpose(1, 2).reshape(B_, C_, g_, g_)
            y = y + F.interpolate(self.sem_ad(t.to(y.dtype)), size=sz, mode="bilinear", align_corners=False)
        h = self.head(y).float()
        B, Kc, Hh, Wh = h.shape
        p = F.softmax(h.flatten(2), -1).view(B, Kc, Hh, Wh)
        xs = (torch.arange(Wh, device=x.device, dtype=torch.float32) + 0.5) / Wh
        ys = (torch.arange(Hh, device=x.device, dtype=torch.float32) + 0.5) / Hh
        r = DECODE_WIN
        if r > 0 and not self.training:
            # 局部重心（文獻：全圖重心會被離群峰拉偏；密集陣列鄰片的角長得一樣）：只在最高峰 ±r 格內取重心
            idx = p.flatten(2).argmax(-1)
            iy, ix = (idx // Wh).float(), (idx % Wh).float()
            gy = torch.arange(Hh, device=x.device, dtype=torch.float32).view(1, 1, Hh, 1)
            gx = torch.arange(Wh, device=x.device, dtype=torch.float32).view(1, 1, 1, Wh)
            m = ((gy - iy[..., None, None]).abs() <= r) & ((gx - ix[..., None, None]).abs() <= r)
            p = p * m
            p = p / p.sum((2, 3), keepdim=True).clamp_min(1e-12)
        return torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)   # B,4,2，座標框中 [0,1]


def arch_of(tag):
    """11/13：不同骨幹靠 tag 辨識（同 color_refine.arch_of）；其他 tag 一律 ConvNeXt-Tiny（= 舊行為）。
    集成的增益過去來自差異（解析度有效、seed 無效），這裡測試骨幹差異。權重都已在本機快取，不需下載。"""
    if "ev2" in tag:
        return "tf_efficientnetv2_s.in21k_ft_in1k"
    if "caf" in tag:
        return "caformer_s18.sail_in22k_ft_in1k"
    return "convnext_tiny.fb_in22k_ft_in1k"


def to_tensor(crops, dev):
    x = (np.stack(crops)[..., ::-1].astype(np.float32) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(dev)


# ------------------------------------------------------------------ 資料
def groups():
    return {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}


def load_set(mod, ids):
    imgs, quads = [], []
    for n, i in enumerate(ids):
        d = json.load(open(os.path.join(TRAIN, mod, "label", i + ".json"), encoding="utf-8"))
        q = [np.asarray(s["points"], np.float64) for s in d["shapes"] if s["label"] != "crack" and len(s["points"]) == 4]
        q = [x for x in q if cv2.contourArea(x.astype(np.float32)) > 20]
        if not q:
            continue
        imgs.append(imread(os.path.join(TRAIN, mod, "image", i + ".jpg")))
        quads += [(len(imgs) - 1, x) for x in q]
    return imgs, quads


def perturb(q, rng):
    c, u, v = frame(q)
    short = min(np.linalg.norm(u), np.linalg.norm(v))
    ab = to_ab(q, c, u, v)
    s = float(np.clip(np.exp(rng.normal(0.02, 0.06)), 0.85, 1.2)); a = float(np.exp(rng.normal(0, 0.03)))
    ab = ab * [s * a, s / a]
    P = from_ab(ab, c, u, v)
    th = math.radians(rng.normal(0, 2.0)); R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    P = (P - c) @ R.T + c + rng.normal(0, 0.04 * short, 2)
    return P + rng.normal(0, 0.015 * short, (4, 2))


def photometric(x, rng):
    x = x.astype(np.float32)
    x = (x - 128) * np.exp(rng.normal(0, 0.15)) + 128 + rng.normal(0, 12)
    if rng.random() < 0.3:
        x = np.clip(x, 0, 255); x = 255 * (x / 255) ** np.exp(rng.normal(0, 0.2))
    if rng.random() < 0.2:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 1.2))
    if rng.random() < 0.3:
        x = x + rng.normal(0, 3, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def sample(imgs, item, rng, aug=True):
    k, q = item
    P0 = perturb(q, rng)
    c, u, v = frame(P0)
    if aug:
        if rng.random() < 0.5:
            u = -u
        if rng.random() < 0.5:
            v = -v
    crop = warp(imgs[k], c, u, v)
    if aug:
        crop = photometric(crop, rng)
    t = order_target(to_ab(q, c, u, v)) / K + 0.5
    return crop, t.astype(np.float32)


def quad_iou(a, b):
    from shapely.geometry import Polygon
    A, B = Polygon(a), Polygon(b)
    if not A.is_valid: A = A.buffer(0)
    if not B.is_valid: B = B.buffer(0)
    i = A.intersection(B).area
    return i / (A.area + B.area - i + 1e-9)


def train(mod, excl=(), tag="", ep=30, seed=0, bs=64):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.9)
    g = groups()
    val = open(os.path.join(HERE, "val_ids.txt")).read().split()
    allid = sorted(os.path.basename(f)[:-4] for f in os.listdir(os.path.join(TRAIN, mod, "image")))
    tr = [i for i in allid if i not in set(val) and g.get(i) not in excl]
    t0 = time.time()
    imgs, items = load_set(mod, tr)
    # 11/11 自我訓練（彩色第一輪有效的做法搬到 EO；預設不啟用）：
    # QR_PSEUDO = 繳交檔（ROOT 相對路徑），該模態測試圖的非 crack 四點外框當偽標註；
    # QR_PSEUDO_VAL = pseudoval 產生的 JSON（work 相對路徑），留出驗證圖用老師模型的修正結果當偽標註（只用影像，不用 GT）。
    pseudo, pval = os.environ.get("QR_PSEUDO"), os.environ.get("QR_PSEUDO_VAL")
    if pseudo:
        Sx = json.load(open(os.path.join(ROOT, pseudo), encoding="utf-8")); n0 = len(items); ncol = 0
        if mod == "IR":
            # 11/12：IR 訓練圖都是灰階；彩色 IR 測試圖的外框來自彩色模型 + 排行榜校準 → 不當灰階模型的偽標註（EO 不受影響）
            sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
            from build_fg_refined_submission import is_color
        for k in sorted(Sx):
            if "/%s/" % mod not in k or not Sx[k]:
                continue
            q = [np.asarray(o["points"], np.float64) for o in Sx[k] if o["label"] != "crack" and len(o["points"]) == 4]
            q = [x for x in q if cv2.contourArea(x.astype(np.float32)) > 20]
            if q:
                im = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
                if mod == "IR" and is_color(im):
                    ncol += 1
                    continue
                imgs.append(im)
                items += [(len(imgs) - 1, x) for x in q]
        print("加入測試圖偽標註 %d 片（%s；略過彩色 IR %d 張）" % (len(items) - n0, pseudo, ncol), flush=True)
    if pval:
        Px = json.load(open(os.path.join(HERE, pval), encoding="utf-8")); n0 = len(items)
        for i in sorted(Px):
            q = [np.asarray(x, np.float64) for x in Px[i] if len(x) == 4]
            q = [x for x in q if cv2.contourArea(x.astype(np.float32)) > 20]
            if q:
                imgs.append(imread(os.path.join(TRAIN, mod, "image", i + ".jpg")))
                items += [(len(imgs) - 1, x) for x in q]
        print("加入驗證圖偽標註 %d 片（%s）" % (len(items) - n0, pval), flush=True)
    vimgs, vitems = load_set(mod, val)
    vrng = np.random.default_rng(12345)
    vsamp = [sample(vimgs, it, vrng, aug=False) for it in vitems[:3000]]
    vframes = []
    print("%s 訓練 %d 張 %d 片、驗證 %d 片（排除 %s）；載入 %.0f s" % (mod, len(imgs), len(items), len(vsamp), list(excl), time.time() - t0), flush=True)
    net = Net(arch=arch_of(tag), drop_path=float(os.environ.get("QR_DROP_PATH", 0)), sem="dino" in tag).to(dev)   # QR_DROP_PATH：Noisy Student 的隨機深度（預設 0）
    # QR_LR / QR_CLIP：IR 在高學習率維持較久時（60 輪、256 版）會在第 11～13 輪 loss 爆掉 → 降 lr + 梯度裁剪
    lr = float(os.environ.get("QR_LR", 3e-4)); clip = float(os.environ.get("QR_CLIP", 0))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    steps = ep * (len(items) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    out = os.path.join(HERE, "runs", "quad_%s%s" % (mod, tag)); log = open(out + ".log", "w", encoding="utf-8")
    best = 1e9
    # 11/13 權重平均（LoViF / NTIRE 2026 多隊共用：EMA、SWA / checkpoint soup）：QR_EMA > 0 時另外存兩份，主模型的訓練過程完全不變
    #   <tag>ema.pt = 每步指數移動平均（衰減 QR_EMA，前期用 (1+t)/(10+t) 暖身）；<tag>swa.pt = 最後 1/3 輪每輪結束權重的等權平均。
    #   凍結的 DINOv2 分支不平均（本來就不變）。
    ema_d = float(os.environ.get("QR_EMA", 0)); gstep = 0
    if ema_d > 0:
        sd0 = net.state_dict()
        ek = [k for k, v in sd0.items() if v.dtype.is_floating_point and not k.startswith("sem.")]
        cur = [sd0[k] for k in ek]                    # 和參數 / 緩衝區共用記憶體，optimizer 更新後自動反映
        ema = [c.detach().float().clone() for c in cur]
        swa, nswa = None, 0
    for e in range(ep):
        net.train(); perm = rng.permutation(len(items)); tl = []; t1 = time.time()
        for b in range(len(items) // bs):
            batch = [sample(imgs, items[j], rng) for j in perm[b * bs:(b + 1) * bs]]
            x = to_tensor([c for c, _ in batch], dev); y = torch.from_numpy(np.stack([t for _, t in batch])).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = net(x)
            loss = (p - y).abs().mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step(); sched.step(); tl.append(loss.item())
            if ema_d > 0:
                with torch.no_grad():
                    d = min(ema_d, (1 + gstep) / (10 + gstep)); gstep += 1
                    torch._foreach_lerp_(ema, [c.float() for c in cur], 1 - d)
        if ema_d > 0 and e >= ep - max(1, ep // 3):
            with torch.no_grad():
                nswa += 1
                if swa is None:
                    swa = [c.detach().float().clone() for c in cur]
                else:
                    torch._foreach_lerp_(swa, [c.float() for c in cur], 1.0 / nswa)
        net.eval(); vl = []
        with torch.no_grad():
            for b in range(0, len(vsamp), 256):
                x = to_tensor([c for c, _ in vsamp[b:b + 256]], dev); y = torch.from_numpy(np.stack([t for _, t in vsamp[b:b + 256]])).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = net(x)
                vl.append((p - y).abs().mean(-1).mean(-1).cpu().numpy())
        vl = float(np.concatenate(vl).mean())
        rec = {"ep": e + 1, "train_l1": float(np.mean(tl)), "val_l1": vl, "sec": round(time.time() - t1)}
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        torch.save(net.state_dict(), out + "_last.pt")
        if vl < best:
            best = vl; torch.save(net.state_dict(), out + ".pt")
    if ema_d > 0:
        sd = net.state_dict()
        for nm, W in (("ema", ema), ("swa", swa)):
            if W is not None:
                o = dict(sd); o.update({k: w.to(sd[k].dtype) for k, w in zip(ek, W)})
                torch.save(o, out + nm + ".pt")
        print("另存 EMA（%.4f）→ %sema.pt、SWA（最後 %d 輪）→ %sswa.pt" % (ema_d, out, nswa, out), flush=True)
    print("最佳 val L1 %.5f → %s.pt" % (best, out))


def load_net(mod, tag=""):
    import re
    global S
    m = re.search(r"_s(\d+)", tag)
    S = int(m.group(1)) if m else 128
    net = Net(pretrained=False, arch=arch_of(tag), sem="dino" in tag)
    net.load_state_dict(torch.load(os.path.join(HERE, "runs", "quad_%s%s.pt" % (mod, tag)), map_location="cpu"))
    net.S = S                       # 每個模型記住自己的裁切邊長（可同時載入 128 與 192 版）
    return net.to(DEV).eval()


@torch.no_grad()
def refine(net, img, polys, iters=1, flip_tta=False, tta4=False):
    """polys：每個外框的點列表 → 修正後的四點（list of 4x2）；點數 < 3 的原樣回傳 None。
    flip_tta：原圖 + 左右鏡射平均（QR_APPLY_TTA=1）。tta4：原圖、左右、上下、旋轉 180° 四個視角平均（QR_APPLY_TTA=4）。
    角點順序 CANON = TL, TR, BR, BL：左右 [1,0,3,2]、x → 1 − x；上下 [3,2,1,0]、y → 1 − y；180° [2,3,0,1]、兩軸都反。"""
    cur = [np.asarray(p, np.float64) for p in polys]
    for _ in range(iters):
        fr, crops = [], []
        for p in cur:
            c, u, v = frame(p); fr.append((c, u, v)); crops.append(warp(img, c, u, v, getattr(net, "S", S)))
        outs = []
        for b in range(0, len(crops), 256):
            x = to_tensor(crops[b:b + 256], DEV)
            with torch.autocast(DEV, dtype=torch.bfloat16):
                t = net(x).float()
                if flip_tta:
                    tf = net(torch.flip(x, [3])).float()        # 左右鏡射：x → 1 − x，角點 TL↔TR、BL↔BR
                    tf = tf[:, [1, 0, 3, 2]]; tf[..., 0] = 1 - tf[..., 0]
                    t = (t + tf) / 2
                elif tta4:
                    tl = net(torch.flip(x, [3])).float()[:, [1, 0, 3, 2]]; tl[..., 0] = 1 - tl[..., 0]
                    tu = net(torch.flip(x, [2])).float()[:, [3, 2, 1, 0]]; tu[..., 1] = 1 - tu[..., 1]
                    tr = net(torch.flip(x, [2, 3])).float()[:, [2, 3, 0, 1]]; tr[..., 0] = 1 - tr[..., 0]; tr[..., 1] = 1 - tr[..., 1]
                    t = (t + tl + tu + tr) / 4
            outs.append(t.cpu().numpy())
        T = np.concatenate(outs) if outs else np.zeros((0, 4, 2))
        cur = [from_ab((T[n].astype(np.float64) - 0.5) * K, *fr[n]) for n in range(len(cur))]
    return cur


def load_groups(mod, spec):
    """spec：'|' 分組、組內 ',' 分成員，例如 ',_sd1|_s192,_s192sd1|_s256'；沒有 '|' 時每個 ',' 成員自成一組（= 舊行為，等權平均）。"""
    groups = spec.split("|") if "|" in spec else spec.split(",")
    return [[load_net(mod, t) for t in (g.split(",") if "|" in spec else [g])] for g in groups]


def refine_groups(groups, img, polys, iters=1):
    """先組內平均、再各組等權平均；只有一組一個模型時和 refine 完全相同。"""
    gm = []
    for g in groups:
        rs = [refine(n, img, polys, iters=iters, flip_tta=os.environ.get("QR_APPLY_TTA") == "1", tta4=os.environ.get("QR_APPLY_TTA") == "4") for n in g]
        gm.append(rs[0] if len(rs) == 1 else [sum(r[i] for r in rs) / len(rs) for i in range(len(polys))])
    if len(gm) >= 3 and os.environ.get("QR_FUSE") == "median":
        # 11/13 中位數融合（LoViF the_last_token / AIIA-Lab）：各組結果逐角點取中位數；預設（未設定）仍是平均
        return [np.median(np.stack([r[i] for r in gm]), 0) for i in range(len(polys))]
    return gm[0] if len(gm) == 1 else [sum(r[i] for r in gm) / len(gm) for i in range(len(polys))]


def scale_poly(P, s):
    c = P.mean(0)
    return c + (P - c) * s


def area_of(p):
    return abs(cv2.contourArea(np.asarray(p, np.float32)))


def val(mod, tag="", iters_list=(1, 2), scales=(1.0, 1.01, 1.02, 1.03), tag2=None):
    sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from build_fg_refined_submission import short_side
    import official_metric as Mt
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    from ovfix_val import fg
    net = load_net(mod, tag)
    net2 = [load_net(mod, t) for t in tag2.split("+")] if tag2 is not None else []   # tag2：以 + 分隔多個模型
    grp = load_groups(mod, os.environ["QR_GROUPS"]) if os.environ.get("QR_GROUPS") else None   # 分組平均（見 load_groups）
    g = groups()
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    W, H = (1920, 1080) if mod == "EO" else (640, 512)
    acc = collections.defaultdict(lambda: np.zeros(4))

    def add(key, objs, G):
        P = [Mt.to_poly(o) for o in objs]; Gp = [Mt.to_poly(x) for x in G]
        r, s = Mt.tiou_image(P, Gp)
        acc[key] += [r, s, len(Gp), len(P)]
    for (m, i), objs in sorted(raw.items()):
        if m != mod:
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        img = imread(os.path.join(TRAIN, mod, "image", i + ".jpg"))
        f = fg(img, o0, mod); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, W, H); f, _ = fix_image(f)
        kind = "EO" if mod == "EO" else ("IR_dense" if short_side(o0) < 40 else "IR_close")
        G = load_gt(mod, i)
        keys = [kind, "ALL", "grp_" + g.get(i, "?")]
        base = [o["points"] for o in f]
        for kk in keys:
            add((kk, "base"), base, G)
        for it in iters_list:
            ref = refine(net, img, base, iters=it)
            for sc in scales:
                pol = [scale_poly(p, sc).tolist() for p in ref]
                for kk in keys:
                    add((kk, "it%d_s%.2f" % (it, sc)), pol, G)
            if it == 1 and grp:
                for kk in keys:
                    add((kk, "ensG"), [p.tolist() for p in refine_groups(grp, img, base)], G)
            if it == 1 and net2:
                # 多個模型（例如 128 與 192 版）四角平均；座標框相同 → 角點順序一致
                refs = [ref] + [refine(n2, img, base, iters=1) for n2 in net2]
                for kk in keys:
                    add((kk, "ens"), [(sum(r[i] for r in refs) / len(refs)).tolist() for i in range(len(ref))], G)
                    if len(refs) > 2 and os.environ.get("QR_FUSE") == "median":
                        # 11/13 中位數融合（LoViF 2026 the_last_token：成員差異大的地方取中位數、不平均）→ 只多印一欄 ensMed
                        add((kk, "ensMed"), [np.median(np.stack([r[i] for r in refs]), 0).tolist() for i in range(len(ref))], G)
                    if len(refs) > 2:
                        add((kk, "ens2"), [((refs[0][i] + refs[1][i]) / 2).tolist() for i in range(len(ref))], G)
                    add((kk, "m2"), [b.tolist() for b in refs[1]], G)
            if it == 1 and os.environ.get("QR_TTA") in ("1", "4"):
                tta = refine(net, img, base, iters=1, flip_tta=True)
                for kk in keys:
                    add((kk, "it1_flip"), [p.tolist() for p in tta], G)
            if it == 1 and os.environ.get("QR_TTA") == "4":
                tta = refine(net, img, base, iters=1, tta4=True)
                for kk in keys:
                    add((kk, "it1_tta4"), [p.tolist() for p in tta], G)
            if it == 1:
                # 閘門：修正前後 IoU < τ（原框有明顯錯誤）才採用修正，否則保留原框
                gi = [quad_iou(np.asarray(b, np.float64), p) for p, b in zip(ref, base)]
                for tau in (0.90, 0.93, 0.95, 0.97):
                    pol = [p.tolist() if v < tau else b for p, b, v in zip(ref, base, gi)]
                    for kk in keys:
                        add((kk, "gate%.2f" % tau), pol, G)
                # 保留面積：修正後的形狀 / 位置，縮放回原外框面積（各場址 GT 鬆緊不同，新場址的大小偏差不可學）
                am = [scale_poly(p, math.sqrt(area_of(b) / max(area_of(p), 1e-9))).tolist() for p, b in zip(ref, base)]
                for kk in keys:
                    add((kk, "it1_am"), am, G)
        ref = refine(net, img, [o["points"] for o in o0], iters=1)          # 從原始 YOLO 外框開始（不經前景裁切）
        for kk in keys:
            add((kk, "raw_it1"), [p.tolist() for p in ref], G)

    def f1(a):
        R, Sm, nG, nP = a
        r, p = R / nG, Sm / nP
        return 2 * r * p / (r + p)
    kinds = sorted({k for k, _ in acc}, key=lambda s: (s.startswith("grp_"), s))
    vars_ = sorted({v for _, v in acc})
    print("%-10s " % "" + " ".join("%11s" % v for v in vars_))
    for kk in kinds:
        print("%-10s " % kk + " ".join("%11.4f" % f1(acc[(kk, v)]) for v in vars_) + "  (GT %d)" % acc[(kk, "base")][2])


def pseudoval(mod, spec, out):
    """11/11：留出驗證圖走和 val() 相同的正式流程外框（YOLO → 前景裁切 → 殘骸 / 合併 / 重疊整理），
    再用老師模型（spec，同 load_groups）修正，存成 {影像: [四點, ...]}，給自我訓練的模擬用（QR_PSEUDO_VAL）。
    模擬「測試圖先被老師標偽標註、學生再修正同一批圖」：學生只看得到影像和老師的輸出，GT 只在 val() 評分時用。"""
    sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
    from geom_fg_refine_val import poly_v2, THR
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    from ovfix_val import fg
    grp = load_groups(mod, spec)
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    W, H = (1920, 1080) if mod == "EO" else (640, 512)
    res = {}
    for (m, i), objs in sorted(raw.items()):
        if m != mod:
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        img = imread(os.path.join(TRAIN, mod, "image", i + ".jpg"))
        f = fg(img, o0, mod); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, W, H); f, _ = fix_image(f)
        base = [o["points"] for o in f if o["label"] != "crack"]
        res[i] = [np.asarray(p, np.float64).round(3).tolist() for p in refine_groups(grp, img, base)] if base else []
    json.dump(res, open(os.path.join(HERE, out), "w", encoding="utf-8"))
    print("%s 驗證圖 %d 張、偽標註 %d 片（老師 %s）→ %s" % (mod, len(res), sum(len(v) for v in res.values()), spec, out))


if __name__ == "__main__":
    mode = sys.argv[1]
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if mode == "pseudoval":
        pseudoval(o["mod"], o.get("spec", ""), o["out"])
    elif mode == "train":
        train(o["mod"], tuple(x for x in o.get("excl", "").split(",") if x), o.get("tag", ""), int(o.get("ep", 30)), int(o.get("seed", 0)))
    elif mode == "val":
        val(o["mod"], o.get("tag", ""), tuple(int(x) for x in o.get("its", "1,2").split(",")),
            tuple(float(x) for x in o.get("scales", "1.0,1.01,1.02,1.03").split(",")), o.get("tag2"))
