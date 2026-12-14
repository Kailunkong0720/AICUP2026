# -*- coding: utf-8 -*-
"""彩色 IR 專用四角點修正（11/5）。
之前兩次把灰階四角點模型套到彩色都掉分（col −0.0049、colKA −0.0038）：輸入是調色盤反推的灰階，紫色冷邊看起來和面板縫一樣暗。
放大彩色圖發現：取 RGB 最大值後，調色盤差異幾乎消失（紫 ≈ 120～160、橘白 ≈ 255），只有主辦單位塗黑的縫 ≈ 0。塗黑的範圍來自標註外框，所以這條暗線就是標註的邊界。
做法：訓練灰階圖照主辦單位的流程模擬彩色（上色 → 依 GT 塗黑 → JPEG 4:2:0），取 RGB 最大值當輸入，沿用同一個四角點架構訓練。
參數：crop 邊長 QR_S、lr 預設 3e-4、grad clip 1.0（高 lr 時較穩定）。
用法：
  python color_refine.py preview                               模擬與真實彩色的最大值影像對照
  python color_refine.py train [tag=] [excl=G02] [ep=30] [seed=0]    → runs/colq<tag>.pt（QR_S=192 時 tag 要含 _s192）
  python color_refine.py val tags=,_s192                       留出圖模擬彩色：舊裁切 vs 修正（並用舊灰階模型當對照，檢查模擬可不可信）
  python color_refine.py apply tags=,_s192 [base=FINAL_submission_regrid_all.json] [out=submission_TC_colq.json] [residual=0|1|2] [shift=dx,dy] [it=1]
"""
import collections, glob, hashlib, json, math, os, pickle, sys, time
import numpy as np
import cv2
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import quad_refine as Q
from build_fg_refined_submission import is_color
LUT_FILE = os.path.join(HERE, "color_sim_lut.npz")
LOG_DIR = os.path.join(HERE, "runs")
MASK_SHIFT = float(os.environ.get("QR_MASK_SHIFT", 0))
SIM2 = float(os.environ.get("QR_SIM2", 0))             # 訓練時每張圖把部分窄縫畫成灰線的機率
SIM2_VAL = os.environ.get("QR_SIM2_VAL") == "1"        # 驗證圖也畫灰線（看模型遇到灰線的表現）
INPUT = os.environ.get("QR_INPUT", "mc")                # 訓練輸入：mc = 最大值通道（預設）；rgb = 完整三通道。最大值在亮區飽和，亮面板之間的縫可能只出現在 G、B 通道；tag 要含 rgb


def get_lut():
    """測試彩色圖估出的調色盤（依亮度分箱）與面板實際用到的索引範圍、JPEG 品質；存檔讓重現時不必重算。"""
    if os.path.exists(LUT_FILE):
        d = np.load(LUT_FILE)
        return d["lut"], float(d["lo"]), float(d["hi"]), int(d["q"])
    from simulate_color_mask_shift import palette_lut, jpeg_quality
    test = sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", "IR", "image", "*.jpg")))
    color_files = [f for f in test if is_color(Q.imread(f))]
    q = int(np.median([jpeg_quality(f) for f in color_files[:40]]))
    lut, (lo, hi) = palette_lut(color_files)
    np.savez(LUT_FILE, lut=lut, lo=lo, hi=hi, q=q)
    return lut, float(lo), float(hi), q


def maxchan(img):
    m = img.max(2)
    return np.stack([m, m, m], 2)


def view(img):
    return img if INPUT == "rgb" else img.max(2)


def arch_of(tag):
    """不同骨幹靠 tag 辨識：預設 ConvNeXt-Tiny。集成的增益過去來自差異（解析度），這裡測試骨幹差異。權重都已在本機快取，不需下載。"""
    if "ev2" in tag:
        return "tf_efficientnetv2_s.in21k_ft_in1k"
    if "caf" in tag:
        return "caformer_s18.sail_in22k_ft_in1k"
    return "convnext_tiny.fb_in22k_ft_in1k"


def refine_mix(tags, nets, img, polys, iters=1):
    """每個模型用自己的輸入（tag 含 rgb 用完整三通道，其他用最大值通道），再等權平均；沒有 rgb 模型時和原本完全相同。"""
    mc = [n for t, n in zip(tags, nets) if "rgb" not in t]; rgb = [n for t, n in zip(tags, nets) if "rgb" in t]
    if not rgb:
        return Q.refine_groups(mc, maxchan(img), polys, iters=iters)
    if not mc:
        return Q.refine_groups(rgb, img, polys, iters=iters)
    a = Q.refine_groups(mc, maxchan(img), polys, iters=iters); b = Q.refine_groups(rgb, img, polys, iters=iters)
    return [(len(mc) * x + len(rgb) * y) / (len(mc) + len(rgb)) for x, y in zip(a, b)]


def sim_color(img, polys, lut, lo, hi, q, rng=None):
    """灰階訓練圖 → 模擬彩色（主辦單位流程：先上色、依標註塗黑、再 JPEG）。rng=None 為固定參數（驗證用）。"""
    from simulate_color_mask_shift import encode
    g = img[..., 0].astype(np.float32)
    # 灰階圖本身已塗黑過，邊緣被 JPEG 拖暗；先用鄰近亮度補回，避免上色後多一圈假的冷邊（真實彩色是上色後才塗黑）
    M0 = (g > 20).astype(np.uint8)
    g2 = np.where(cv2.erode(M0, np.ones((3, 3), np.uint8)) > 0, g, cv2.dilate(g, np.ones((5, 5), np.uint8)))
    vals = g[M0 > 0]
    if vals.size < 100:
        vals = np.array([0.0, 255.0])
    if rng is None:
        a, b = np.percentile(vals, [1, 99.5]); l, h = lo, hi; gamma = 1.5
    else:
        a, b = np.percentile(vals, [rng.uniform(.5, 10), rng.uniform(97, 99.9)])
        l, h = lo + rng.normal(0, 12), hi + rng.normal(0, 12)
        gamma = float(np.clip(np.exp(rng.normal(.5, .5)), .6, 4))     # 真實彩色的面板常落在紫～橘，灰階直接對應會整張偏亮
    t = np.clip((g2 - a) / (b - a + 1e-6), 0, 1) ** gamma
    idx = l + t * (h - l)
    if rng is not None and rng.random() < .7:
        # 真實彩色的面板邊常有一條冷帶（紫色，最大值約 120～160，但不是縫）；訓練要學會區分冷帶和塗黑的縫
        band = np.zeros(g.shape, np.float32)
        side = int(rng.integers(4))
        for p in polys:
            if len(p) != 4 or rng.random() > .6:
                continue
            q_ = np.asarray(p, np.float32); c = q_.mean(0)
            q_ = q_[np.argsort(np.arctan2(q_[:, 1] - c[1], q_[:, 0] - c[0]))]
            a0, a1 = q_[side], q_[(side + 1) % 4]; b1, b0 = q_[(side + 2) % 4], q_[(side + 3) % 4]
            f = min(rng.uniform(1.5, 6) / max(np.linalg.norm(b0 - a0), 1), .4)
            strip = np.array([a0, a1, a1 + f * (b1 - a1), a0 + f * (b0 - a0)])
            cv2.fillPoly(band, [np.round(strip).astype(np.int32)], float(rng.uniform(40, 110)))
        idx = idx - cv2.GaussianBlur(band, (0, 0), 1.0)
    col = lut[np.clip(idx, 0, 255).astype(np.uint8)].copy()
    M = np.zeros(g.shape, np.uint8)
    for p in polys:
        # QR_MASK_SHIFT=0.5：塗黑範圍相對 GT 偏 (−0.5, −0.5)，模擬 EO 的 GT 與遮罩關係（EO GT 相對遮罩 +0.49, +0.48）
        cv2.fillPoly(M, [np.round(np.asarray(p, np.float32) - MASK_SHIFT).astype(np.int32)], 1)   # 標註塗黑範圍
    col[M == 0] = 0
    if (rng is not None and rng.random() < SIM2) or (rng is None and SIM2_VAL):
        # 真實彩色很多面板之間不是黑縫而是灰線（標註框幾乎相接，沒被塗黑；test_384 有 91 片卻只有 6 個連通區塊）。
        # 把窄縫的一部分改畫成暗紫線（最大值約 100～160），和黑縫混在同一張圖
        k = 3 if rng is None else int(rng.choice((3, 5)))
        gap = (cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0) & (M == 0)
        H_, W_ = g.shape
        if rng is None:
            keep = cv2.resize(np.random.default_rng(0).random((8, 10), dtype=np.float32), (W_, H_), interpolation=cv2.INTER_NEAREST) < .7
            drop = 100.0
        else:
            keep = cv2.resize(rng.random((8, 10), dtype=np.float32), (W_, H_), interpolation=cv2.INTER_NEAREST) < rng.uniform(.3, 1)
            drop = float(rng.uniform(60, 140))
        idx_gap = np.clip(cv2.blur(idx.astype(np.float32), (5, 5)) - drop, l, 255).astype(np.uint8)
        if rng is None or rng.random() < .5:
            gap = cv2.dilate(gap.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0     # 真實的灰線約 2～3 px 寬，比塗黑的縫寬
        col[gap & keep] = lut[idx_gap[gap & keep]]
    return encode(col, q if rng is None else int(rng.integers(q - 5, min(q + 3, 100))), 2)


def gt_polys(mod, i):
    d = json.load(open(os.path.join(Q.TRAIN, mod, "label", i + ".json"), encoding="utf-8"))
    return [s["points"] for s in d["shapes"] if len(s["points"]) >= 3]


def run_preview():
    from build_fg_refined_submission import short_side
    lut, lo, hi, q = get_lut()
    print("JPEG %d，索引範圍 %.0f～%.0f" % (q, lo, hi))
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_regrid_all.json"), encoding="utf-8"))
    col = [k for k in sorted(S) if "/IR/" in k and S[k] and is_color(Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))))]
    ids = open(os.path.join(HERE, "val_ids.txt")).read().split()
    grp = Q.groups(); pick = []
    for i in ids:
        P = gt_polys("IR", i)
        if P:
            s = float(np.median([min(cv2.minAreaRect(np.asarray(p, np.float32))[1]) for p in P]))
            if 26 <= s <= 50 and len(P) > 20:
                pick.append((i, s))
    print("驗證圖面板短邊 26～50 px：%d 張 %s" % (len(pick), collections.Counter(grp.get(i) for i, _ in pick)))
    rows = []
    for k, (i, s) in zip(col[10:13], pick[:3]):
        real = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg"))
        sim = sim_color(img, gt_polys("IR", i), lut, lo, hi, q)
        C = np.array([np.mean(o["points"], 0) for o in S[k]]); c = np.median(C, 0).astype(int)
        G = np.array([np.mean(p, 0) for p in gt_polys("IR", i)]); c2 = np.median(G, 0).astype(int)

        def z(x, c):
            x0, y0 = max(c[0] - 55, 0), max(c[1] - 40, 0)
            return cv2.resize(x[y0:y0 + 80, x0:x0 + 110], (440, 320), interpolation=cv2.INTER_NEAREST)
        rows.append(np.hstack([z(real, c), z(maxchan(real), c), z(sim, c2), z(maxchan(sim), c2), z(img, c2)]))
    out = os.path.join(os.environ.get("QR_OUT", HERE), "colq_preview.png")
    cv2.imencode(".png", np.vstack(rows))[1].tofile(out)
    print("欄位：真實彩色 / 真實最大值 / 模擬彩色 / 模擬最大值 / 原灰階 →", out)


def load_views(ids, lut, lo, hi, q, rng, V):
    imgs, items = [], []
    for i in ids:
        d = json.load(open(os.path.join(Q.TRAIN, "IR", "label", i + ".json"), encoding="utf-8"))
        q4 = [np.asarray(s["points"], np.float64) for s in d["shapes"] if s["label"] != "crack" and len(s["points"]) == 4]
        q4 = [x for x in q4 if cv2.contourArea(x.astype(np.float32)) > 20]
        if not q4:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg")); P = [s["points"] for s in d["shapes"] if len(s["points"]) >= 3]
        k0 = len(imgs)
        for _ in range(V):
            imgs.append(view(sim_color(img, P, lut, lo, hi, q, rng)))     # 預設只存單通道，省記憶體；裁切後才複製成三通道
        items += [(k0, x) for x in q4]
    return imgs, items


def three(c):
    return c if c.ndim == 3 else np.stack([c, c, c], 2)


def run_train(tag="", excl=(), ep=30, seed=0, bs=64, V=3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    torch.cuda.set_per_process_memory_fraction(0.6)
    lut, lo, hi, q = get_lut()
    g = Q.groups(); val = set(open(os.path.join(HERE, "val_ids.txt")).read().split())
    allid = sorted(os.path.basename(f)[:-4] for f in os.listdir(os.path.join(Q.TRAIN, "IR", "image")))
    tr = [i for i in allid if i not in val and g.get(i) not in excl]
    t0 = time.time()
    imgs, items = load_views(tr, lut, lo, hi, q, rng, V)
    pseudo = os.environ.get("QR_PSEUDO")
    if pseudo:
        # 自我訓練（醫學影像跨模態常用）：真實彩色圖 + 排行榜驗證過的最終檔外框當偽標註，讓模型看過真實的冷帶與 JPEG；全域位置也跟著最終檔
        S = json.load(open(os.path.join(ROOT, pseudo), encoding="utf-8")); n0 = len(items)
        for k in sorted(S):
            if "/IR/" not in k or not S[k]:
                continue
            im = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            if not is_color(im):
                continue
            # QR_PSEUDO_SHIFT：最終檔已拿掉模型的全域平移；訓練會翻轉、模擬又是對稱的遮罩關係，所以把偽標註移回模型原本的位置，兩邊才一致
            psh = np.array([float(x) for x in os.environ.get("QR_PSEUDO_SHIFT", "0,0").split(",")])
            q4 = [np.asarray(o["points"], np.float64) + psh for o in S[k] if len(o["points"]) == 4 and cv2.contourArea(np.asarray(o["points"], np.float32)) > 20]
            k0 = len(imgs); imgs += [view(im)] * V
            items += [(k0, x) for x in q4]
        print("加入真實彩色偽標註 %d 片（%s）" % (len(items) - n0, pseudo), flush=True)
    vimgs, vitems = load_views(sorted(val), lut, lo, hi, q, np.random.default_rng(12345), 1)
    vrng = np.random.default_rng(12345)
    vsamp = [Q.sample(vimgs, it, vrng, aug=False) for it in vitems[:3000]]
    vsamp = [(three(c), t) for c, t in vsamp]
    print("訓練 %d 片（%d 視角）、驗證 %d 片（排除 %s）；載入 %.0f s" % (len(items), V, len(vsamp), list(excl), time.time() - t0), flush=True)
    net = Q.Net(arch=arch_of(tag)).cuda()
    lr = float(os.environ.get("QR_LR", 3e-4)); clip = float(os.environ.get("QR_CLIP", 1.0))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    steps = ep * (len(items) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    out = os.path.join(HERE, "runs", "colq%s" % tag); log = open(out + ".log", "w", encoding="utf-8")
    best = 1e9
    for e in range(ep):
        net.train(); perm = rng.permutation(len(items)); tl = []; t1 = time.time()
        for b in range(len(items) // bs):
            batch = []
            for j in perm[b * bs:(b + 1) * bs]:
                k, x = items[j]
                if MASK_SHIFT:
                    # 偏移有方向：不能隨機翻轉，否則模型學不到（第一次訓練 val L1 明顯較高就是這個原因）
                    c, t_ = Q.sample(imgs, (k + int(rng.integers(V)), x), rng, aug=False)
                    batch.append((Q.photometric(c, rng), t_))
                else:
                    batch.append(Q.sample(imgs, (k + int(rng.integers(V)), x), rng))
            x = Q.to_tensor([three(c) for c, _ in batch], "cuda"); y = torch.from_numpy(np.stack([t for _, t in batch])).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = net(x)
            loss = (p - y).abs().mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step(); sched.step(); tl.append(loss.item())
        net.eval(); vl = []
        with torch.no_grad():
            for b in range(0, len(vsamp), 256):
                x = Q.to_tensor([c for c, _ in vsamp[b:b + 256]], "cuda"); y = torch.from_numpy(np.stack([t for _, t in vsamp[b:b + 256]])).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = net(x)
                vl.append((p - y).abs().mean(-1).mean(-1).cpu().numpy())
        vl = float(np.concatenate(vl).mean())
        rec = {"ep": e + 1, "train_l1": round(float(np.mean(tl)), 5), "val_l1": round(vl, 5), "sec": round(time.time() - t1)}
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if vl < best:
            best = vl; torch.save(net.state_dict(), out + ".pt")
    print("最佳 val L1 %.5f → %s.pt" % (best, out))


def load_col(tag):
    import re
    m = re.search(r"_s(\d+)", tag)
    net = Q.Net(pretrained=False, arch=arch_of(tag))
    net.load_state_dict(torch.load(os.path.join(HERE, "runs", "colq%s.pt" % tag), map_location="cpu"))
    net.S = int(m.group(1)) if m else 128
    return net.to(Q.DEV).eval()


def run_val(tags, iters=1):
    import official_metric as M
    from color_fgfix import trim
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from ir_color import normalize_ir
    lut, lo, hi, q = get_lut()
    ids = sorted(open(os.path.join(HERE, "val_ids.txt")).read().split())
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb")); g = Q.groups()
    nets = [[load_col(t)] for t in tags]
    old = Q.load_groups("IR", ",_s192")
    acc = collections.defaultdict(lambda: np.zeros(4)); moved = []

    def add(key, pol, G):
        r, s = M.tiou_image([M.to_poly(p) for p in pol], G); acc[key] += [r, s, len(G), len(pol)]
    for i in ids:
        polys = [p for p in (poly_v2(o["xy"], "IR") for o in raw.get(("IR", i), []) if o["conf"] >= THR[o["label"]]) if p]
        if not polys:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg")); gt = load_gt("IR", i)
        sim = sim_color(img, gt_polys("IR", i), lut, lo, hi, q)
        base = [p for p in trim(sim, polys, .5, False) if p is not None]
        G = [M.to_poly(x) for x in gt]
        kind = "G02" if g.get(i) == "G02" else "其他"
        new = refine_mix(tags, nets, sim, [np.asarray(p, float) for p in base], iters=iters)
        ctl = Q.refine_groups(old, normalize_ir(sim), [np.asarray(p, float) for p in base])
        for nm, pol in (("舊裁切", base), ("彩色模型", [p.tolist() for p in new]), ("舊灰階模型（對照）", [p.tolist() for p in ctl])):
            for key in (kind, "全部", g.get(i, "?")):
                add((key, nm), pol, G)
    f1 = lambda a: 2 * (a[0] / a[2]) * (a[1] / a[3]) / (a[0] / a[2] + a[1] / a[3])
    for key in ["全部", "G02", "其他"] + sorted({k for k, _ in acc if k.startswith("G") and k != "G02"}):
        print("%-5s %s" % (key, "  ".join("%s %.4f" % (nm, f1(acc[(key, nm)])) for nm in ("舊裁切", "彩色模型", "舊灰階模型（對照）"))))


def run_apply(tags, base, out, iters=1, residual=0, shift=(0.0, 0.0), lam=1.0):
    """residual=1：只取每片自己的修正，拿掉全域平移，每片面積縮放回原框（排行榜 0.8886725）。
    residual=2：同樣拿掉全域平移，但只拿掉全域面積變化，保留每片自己的大小修正（排行榜 0.8893606，最終檔）。shift：之後再加的全域平移（探測用）。
    排行榜 col / colKA 證實整體往左上移 0.5 px 會掉分；EO 的 GT 相對遮罩本來就有 (+0.49, +0.48) 的偏移，彩色現況的四邊也幾乎等於 EO 的關係
    （彩色現況 L +1.51 R −0.53 T +1.40 B −0.30；EO GT L +1.41 R −0.43 T +1.05 B −0.09）→ 彩色和 EO 可能是同一條塗黑流程，全域位置不該動。"""
    from shapely.geometry import Polygon
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    nets = [[load_col(t)] for t in tags]
    st = collections.Counter(); ar, ious, dx, dy = [], [], [], []

    def P(p):
        x = Polygon(p)
        return x if x.is_valid else x.buffer(0)
    keys, refs = [], {}
    for k in sorted(S):
        if "/IR/" not in k or not S[k]:
            continue
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        if not is_color(img):
            continue
        keys.append(k)
        refs[k] = refine_mix(tags, nets, img, [np.asarray(o["points"], np.float64) for o in S[k]], iters=iters)
    if residual:
        d0, r0 = [], []
        for k in keys:
            for o, b in zip(S[k], refs[k]):
                A = P(o["points"]); B = P(b)
                if A.area > 0 and B.area > 0:
                    d0.append((B.centroid.x - A.centroid.x, B.centroid.y - A.centroid.y)); r0.append(B.area / A.area)
        med = np.median(np.array(d0), 0); gr = float(np.median(r0))
        print("拿掉全域平移 dx %+.3f dy %+.3f；全域面積比 %.4f；再加平移 %s" % (med[0], med[1], gr, shift))
        for k in keys:
            out_ = []
            for o, b in zip(S[k], refs[k]):
                A = P(o["points"]); B = P(b)
                if B.area > 0 and A.area > 0:
                    s = float(np.sqrt(A.area / max(B.area, 1e-9))) if residual == 1 else 1 / np.sqrt(gr)
                    n_ = Q.scale_poly(b, s) - med + np.asarray(shift)
                    if lam != 1.0:
                        # 修正幅度放大 / 縮小（模型在新領域可能修得不夠）：四邊相對原框的最小外接矩形位移乘上 lam
                        box = cv2.boxPoints(cv2.minAreaRect(np.asarray(o["points"], np.float32))).astype(np.float64)
                        match = [box[int(np.argmin(np.linalg.norm(box - c_, axis=1)))] for c_ in n_]
                        n_ = np.array(match) + lam * (n_ - np.array(match))
                    out_.append(n_)
                else:
                    out_.append(b)
            refs[k] = out_
    for k in keys:
        src = [np.asarray(o["points"], np.float64) for o in S[k]]
        ref = refs[k]
        new = []
        for o, a, b in zip(S[k], src, ref):
            A, B = P(a), P(b)
            i = A.intersection(B).area; iou = i / (A.area + B.area - i + 1e-9)
            if B.is_valid and B.area > 0 and iou >= .7 and .8 <= B.area / max(A.area, 1e-9) <= 1.25:
                st["refined"] += 1; ar.append(B.area / A.area); ious.append(iou)
                dx.append(B.centroid.x - A.centroid.x); dy.append(B.centroid.y - A.centroid.y)
                new.append(dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in b]))
            else:
                st["kept"] += 1; new.append(o)
        S[k] = new
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s；面積比中位 %.4f、和原框 IoU 平均 %.4f、中心位移 dx %+.3f dy %+.3f → %s（SHA-256 %s）" % (
        dict(st), np.median(ar), np.mean(ious), np.median(dx), np.median(dy), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "preview":
        run_preview()
    elif sys.argv[1] == "train":
        run_train(o.get("tag", ""), tuple(x for x in o.get("excl", "").split(",") if x), int(o.get("ep", 30)), int(o.get("seed", 0)), int(o.get("bs", 64)))
    elif sys.argv[1] == "val":
        run_val(o.get("tags", "").split(","), int(o.get("it", 1)))
    else:
        run_apply(o.get("tags", "").split(","), o.get("base", "FINAL_submission_regrid_all.json"), o.get("out", "submission_TC_colq.json"), int(o.get("it", 1)), int(o.get("residual", "0")),
                  tuple(float(x) for x in o.get("shift", "0,0").split(",")), float(o.get("lam", 1)))
