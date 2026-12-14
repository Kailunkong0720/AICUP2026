# -*- coding: utf-8 -*-
"""[fork-2] DINOv3 7B 在本機 5070 Ti（16 GB）重做遠端 CONAN 沒抓回來的兩個分數檔，並補完 7B 自我訓練 rgb / both（11/26，使用者指示）。
7B 權重 bf16 約 13.4 GB，放不進 16 GB 顯卡 → 權重留在 CPU，一次只把 1 個 block（約 335 MB）搬上 GPU：
  每次取一大塊樣本（chunk），先做 patch_embed / 位置編碼，接著 40 個 block 逐一搬上 GPU、對整塊樣本算完再換下一個 block，最後 norm。
  每個樣本的運算和直接呼叫 model.forward_features 完全相同（同 autocast bf16、同 bf16 權重），只是順序不同。
特徵定義完全照遠端 conan_scripts/common.py：
  灰階 feats（Fg / Fc / Ft）= 灰階通道放大 2 倍 → CLS、patch 平均、patch 最大、最熱 patch + 4 個亮度純量 ×10（16,388 維）
  RGB rgb_feats（Fr）= RGB 切圖放大到 224 → CLS、面板內部 patch 平均 / 最大、全部 patch 平均（16,384 維）
資料：D:/AICUP_ext/remote_bundle/bundle.npz（work/export_remote.py 產生，和遠端同一份；不含排行榜已知集）。
步驟：
  feats       抽 4 組特徵 → D:/AICUP_ext/fork2_feats/vit7b_<F>.npy（float32，逐組存，中斷可續）
  g04 [C=]    留出 G04 驗證（同遠端 probe.py；遠端 7B C=0.001：灰階 AP .920 / 上色 .834 / 命中 167）→ 確認本機特徵和遠端一致
  refit [C=]  全資料重擬合（同遠端 refit.py，C=0.001）→ work/fork2_probe_vit7b_scores.json
  self [C=]   交叉擬合自我訓練（同遠端 selftrain.py，C=0.01，gray / rgb / both）→ work/fork2_self_vit7b_<view>_scores.json
用法：python fork2_vit7b.py feats|g04|refit|self|all [C=...] [chunk=4096] [mb=256]
"""
import copy, os, sys, time
os.environ.setdefault("HF_HUB_CACHE", __import__("ext_path").dev("D:/AICUP_ext/hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "conan_scripts"))
import common as K                                   # 遠端共用函式（to_json、MEAN / STD）；資料路徑改本機
K.DATA = __import__("ext_path").dev("D:/AICUP_ext/remote_bundle/bundle.npz")
NAME = "vit_7b_patch16_dinov3.lvd1689m"
FEAT = __import__("ext_path").dev("D:/AICUP_ext/fork2_feats")
MEAN, STD = K.MEAN.cuda(), K.STD.cuda()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build():
    """bf16 建模型（約 13.4 GB RAM，不經過 fp32 的 27 GB），逐個 tensor 從 safetensors 載入；最後 .to(bf16) 同遠端 make_model。"""
    import timm
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    path = hf_hub_download("timm/" + NAME, "model.safetensors")
    torch.set_default_dtype(torch.bfloat16)
    m = timm.create_model(NAME, pretrained=False, num_classes=0)
    torch.set_default_dtype(torch.float32)
    sd = m.state_dict()
    with safe_open(path, "pt") as f:
        keys = set(f.keys())
        miss, extra = set(sd) - keys, keys - set(sd)
        assert not miss, "權重缺 %s" % sorted(miss)[:5]
        for k in sd:
            sd[k].copy_(f.get_tensor(k))
    if extra:
        log("權重檔多出（不用）：", sorted(extra)[:5])
    m = m.to(torch.bfloat16).eval()
    for n, mod in m.named_children():                # blocks 以外（patch_embed、rope、norm…）放 GPU
        if n != "blocks":
            mod.cuda()
    for n in ("cls_token", "reg_token", "pos_embed"):
        p = getattr(m, n, None)
        if isinstance(p, torch.nn.Parameter):
            p.data = p.data.cuda()
    gblk = copy.deepcopy(m.blocks[0]).cuda()          # GPU 上的 block 容器，依序換成第 i 個 block 的權重
    log("模型載入完成：%d blocks、prefix %d" % (len(m.blocks), m.num_prefix_tokens))
    return m, gblk


def stream(m, gblk, n, make_img, post, chunk, mb):
    """對 n 個樣本：make_img(b0, b1) → 已正規化的 GPU 影像；post(t, b0, b1) → 特徵（t = norm 後的 token，float32）。"""
    out = []
    t0 = time.time()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for c0 in range(0, n, chunk):
            c1 = min(n, c0 + chunk)
            xs, rng = [], []
            for b0 in range(c0, c1, mb):
                b1 = min(c1, b0 + mb)
                x = m.patch_embed(make_img(b0, b1))
                x, rope = m._pos_embed(x)
                xs.append(m.norm_pre(x)); rng.append((b0, b1))
            for blk in m.blocks:
                for gp, cp in zip(gblk.parameters(), blk.parameters()):
                    gp.data.copy_(cp.data)
                for j in range(len(xs)):
                    xs[j] = gblk(xs[j], rope=rope)
            for x, (b0, b1) in zip(xs, rng):
                out.append(post(m.norm(x).float(), b0, b1))
            del xs
            el = time.time() - t0
            log("  %d / %d（%.0f s，預估剩 %.0f s）" % (c1, n, el, el / c1 * (n - c1)))
    return np.concatenate(out)


def gray_feats(m, gblk, X, chunk, mb):
    """= common.feats（ViT 分支）"""
    npre = m.num_prefix_tokens
    cache = {}

    def make_img(b0, b1):
        x = torch.from_numpy(np.asarray(X[b0:b1], np.float32)).cuda()
        g = x[:, 2:3].clamp(0, 1)
        cache[b0] = (x, g)
        img = F.interpolate(g, scale_factor=2, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        return (img - MEAN) / STD

    def post(t, b0, b1):
        x, g = cache.pop(b0)
        cls, pt = t[:, 0], t[:, npre:]
        heat = F.avg_pool2d(F.interpolate(g, scale_factor=2, mode="bilinear", align_corners=False), 16).flatten(1)
        hot = pt[torch.arange(len(pt)), heat.argmax(1)]
        f = torch.cat([cls, pt.mean(1), pt.amax(1), hot], 1)
        sc = torch.stack([x[:, 0].mean((1, 2)), x[:, 0].amax((1, 2)), x[:, 1].amax((1, 2)),
                          torch.quantile(x[:, 1].flatten(1), 0.98, dim=1)], 1)
        return torch.cat([f, sc * 10], 1).cpu().numpy()

    return stream(m, gblk, len(X), make_img, post, chunk, mb)


def rgb_feats(m, gblk, X, chunk, mb):
    """= common.rgb_feats"""
    npre = m.num_prefix_tokens

    def make_img(b0, b1):
        x = torch.from_numpy(X[b0:b1]).cuda().permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return (x - MEAN) / STD

    def post(t, b0, b1):
        pt = t[:, npre:]
        side = int(round(pt.shape[1] ** 0.5)); g = pt.view(len(pt), side, side, -1)
        a = int(round(side * 0.115)); inner = g[:, a:side - a, a:side - a].flatten(1, 2)
        return torch.cat([t[:, 0], inner.mean(1), inner.amax(1), pt.mean(1)], 1).cpu().numpy()

    return stream(m, gblk, len(X), make_img, post, chunk, mb)


def fpath(k):
    return os.path.join(FEAT, "vit7b_%s.npy" % k)


def do_feats(chunk, mb):
    os.makedirs(FEAT, exist_ok=True)
    todo = [k for k in ("Ft", "Fr", "Fg", "Fc") if not os.path.exists(fpath(k))]   # 自我訓練要的 Ft / Fr 先做
    if not todo:
        log("特徵都已存在"); return
    torch.cuda.set_per_process_memory_fraction(0.85)
    m, gblk = build()
    src = {"Fg": "Xg", "Fc": "Xc", "Ft": "Xt", "Fr": "Xrgb"}
    for k in todo:
        X = K.load_bundle(src[k])[src[k]]
        log("%s：%s %s" % (k, X.shape, X.dtype))
        # RGB 224 每個樣本 201 個 token（灰階 101 個）→ chunk、mb 都減半，GPU 記憶體和灰階相同
        Fx = rgb_feats(m, gblk, X, max(1, chunk // 2), max(1, mb // 2)) if k == "Fr" else gray_feats(m, gblk, X, chunk, mb)
        np.save(fpath(k) + ".tmp.npy", Fx.astype(np.float32)); os.replace(fpath(k) + ".tmp.npy", fpath(k))
        log("→ %s %s" % (fpath(k), Fx.shape))
        del X, Fx
    del m, gblk; torch.cuda.empty_cache()


def lr(C):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, class_weight="balanced", max_iter=3000)


def do_g04(C):
    from sklearn.metrics import average_precision_score as AP
    from sklearn.preprocessing import StandardScaler
    t0 = time.time()
    Fg, Fc = np.load(fpath("Fg")), np.load(fpath("Fc"))
    d = K.load_bundle("y", "grp")
    y, va = d["y"].astype(int), d["grp"] == "G04"; tr = ~va; n = int(y[va].sum())
    Xtr = np.concatenate([Fg[tr], Fc[tr]])
    sc = StandardScaler().fit(Xtr)
    clf = lr(C).fit(sc.transform(Xtr), np.concatenate([y[tr], y[tr]]))
    msg = "7B 留出 G04（C=%g，%d hotspot）" % (C, n)
    for nm, F_ in (("灰階", Fg[va]), ("上色", Fc[va])):
        p = clf.predict_proba(sc.transform(F_))[:, 1]; top = np.argsort(-p)[:n]
        msg += "｜%s AP %.3f、前 %d 命中 %d" % (nm, AP(y[va], p), n, int(y[va][top].sum()))
    log(msg + "（%.0f s；遠端：灰階 .920 / 上色 .834 / 命中 167）" % (time.time() - t0))


def do_refit(C):
    """= 遠端 refit.py（StandardScaler(ddof=0) + LR）"""
    t0 = time.time()
    Fg = np.load(fpath("Fg")); n, D = Fg.shape
    d = K.load_bundle("y", "tkeys"); y = d["y"].astype(int)
    X = np.empty((2 * n, D), np.float64); X[:n] = Fg; del Fg
    X[n:] = np.load(fpath("Fc"))
    mean = X.mean(0); X -= mean
    ss = np.zeros(D)
    for b in range(0, 2 * n, 4096):
        ss += (X[b:b + 4096] ** 2).sum(0)
    scale = np.sqrt(ss / (2 * n)); scale[scale == 0] = 1.0
    X /= scale
    clf = lr(C).fit(X, np.concatenate([y, y])); del X
    log("LR 完成（迭代 %d，%.0f s）" % (int(clf.n_iter_[0]), time.time() - t0))
    Ft = np.load(fpath("Ft")); p = np.empty(len(Ft))
    for b in range(0, len(Ft), 4096):
        p[b:b + 4096] = clf.predict_proba((Ft[b:b + 4096].astype(np.float64) - mean) / scale)[:, 1]
    path = os.path.join(HERE, "fork2_probe_vit7b_scores.json")
    log("→ %s（C=%g，%d 片，%.0f s）" % (path, C, K.to_json(d["tkeys"], p, path), time.time() - t0))


def do_self(C):
    """= 遠端 selftrain.py"""
    from sklearn.preprocessing import StandardScaler

    def auc(y, p):
        order = np.argsort(p); r = np.empty(len(p)); r[order] = np.arange(len(p))
        pos = y == 1; n1, n0 = pos.sum(), (~pos).sum()
        return (r[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)

    d = K.load_bundle("tkeys", "pos", "neg", "cfold")
    tkeys, pos, neg, fold = d["tkeys"], d["pos"].astype(bool), d["neg"].astype(bool), d["cfold"]
    Ft, Fr = np.load(fpath("Ft")), np.load(fpath("Fr"))
    log("彩色面板 %d：偽正 %d、偽負 %d、邊界不訓練 %d" % (len(tkeys), pos.sum(), neg.sum(), (~pos & ~neg).sum()))
    for v in ("gray", "rgb", "both"):
        t0 = time.time()
        Fx = {"gray": Ft, "rgb": Fr}.get(v)
        if Fx is None:
            Fx = np.concatenate([Ft, Fr], 1)
        p = np.zeros(len(tkeys))
        for f in range(5):
            tr = (fold != f) & (pos | neg); te = fold == f
            sc = StandardScaler().fit(Fx[tr])
            clf = lr(C).fit(sc.transform(Fx[tr]), pos[tr].astype(int))
            p[te] = clf.predict_proba(sc.transform(Fx[te]))[:, 1]
        path = os.path.join(HERE, "fork2_self_vit7b_%s_scores.json" % v)
        K.to_json(tkeys, p, path)
        m = pos | neg; top = np.argsort(-p)[:int(pos.sum())]
        log("%s：偽標籤交叉擬合 AUC %.4f｜前 %d 名中現有選片 %d、邊界帶 %d → %s（%.0f s）" % (
            v, auc(pos[m].astype(int), p[m]), len(top), int(pos[top].sum()), int((~pos & ~neg)[top].sum()),
            os.path.basename(path), time.time() - t0))


if __name__ == "__main__":
    step = sys.argv[1]
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    chunk, mb = int(o.get("chunk", 4096)), int(o.get("mb", 256))
    if step in ("feats", "all"):
        do_feats(chunk, mb)
    if step in ("self", "all"):
        do_self(float(o.get("C", 0.01)) if step == "self" else 0.01)
    if step in ("g04", "all"):
        do_g04(float(o.get("C", 0.001)) if step == "g04" else 0.001)
    if step in ("refit", "all"):
        do_refit(float(o.get("C", 0.001)) if step == "refit" else 0.001)
