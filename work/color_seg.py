# -*- coding: utf-8 -*-
"""分割式彩色外框（11/6）：和四角點模型原理不同，輸出面板遮罩，再擬合四邊形（醫學影像常見的 U-Net + 邊界損失做法）。
四角點模型直接回歸座標；這裡先判斷每個像素屬不屬於中央這片面板，四條邊各用邊界點做直線擬合，所以單點誤差會被整條邊平均掉。
輸入和訓練資料與 color_refine 相同（模擬彩色的 RGB 最大值，同樣的裁切與擾動）。
用法：
  python color_seg.py train [tag=] [ep=25] [seed=0]    → runs/cseg<tag>.pt
  python color_seg.py val [tag=]                       模擬彩色留出圖：舊裁切 vs 分割式
  python color_seg.py apply [tag=] [out=submission_TC_colqU.json] [base=FINAL_submission_regrid_all.json] [blend=_,_s192]
         blend：和四角點模型平均（角點座標），留空 = 只用分割式；一律拿掉全域平移與全域面積變化（同 residual=2）
"""
import collections, hashlib, json, os, pickle, sys, time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import quad_refine as Q
import color_refine as CR
from build_fg_refined_submission import is_color


class SegNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        import timm
        self.b = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=pretrained, features_only=True, out_indices=(0, 1, 2))
        ch = self.b.feature_info.channels()
        self.l = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in ch])
        self.low = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU())    # 全解析度分支：縫只有 1～2 px
        self.mid = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Conv2d(96, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 1, 1))

    def forward(self, x):
        f = self.b(x)
        sz = f[0].shape[-2:]
        y = sum(F.interpolate(l(t), size=sz, mode="bilinear", align_corners=False) if i else l(t) for i, (l, t) in enumerate(zip(self.l, f)))
        y = F.interpolate(self.mid(y), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([y, self.low(x)], 1)).squeeze(1)


def target_mask(t, S):
    """t：4 個角點（座標框內 0～1）→ S×S 的面板遮罩（像素中心落在四邊形內，次像素精度用 shift）。"""
    m = np.zeros((S, S), np.uint8)
    cv2.fillPoly(m, [np.round(t * S * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(np.float32)


def fit_quad(p, start):
    """機率圖 p（S×S）與起始角點 start（0～1，TL,TR,BR,BL）→ 四邊直線擬合後的角點。每邊沿法線找 0.5 交叉點（次像素）。"""
    S = p.shape[0]
    a = start * S - .5
    lines = []
    for i in range(4):
        P0, P1 = a[i], a[(i + 1) % 4]
        d = P1 - P0; L = np.linalg.norm(d) + 1e-6; d = d / L
        n = np.array([d[1], -d[0]])              # 順時針角點：往外
        pts = []
        for t in np.linspace(.08, .92, 24):
            c = P0 + t * L * d
            s = np.arange(-S * .12, S * .12 + .01, .5)
            xy = c[None] + s[:, None] * n
            v = cv2.remap(p, xy[:, 0].astype(np.float32).reshape(-1, 1), xy[:, 1].astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
            idx = np.where((v[:-1] >= .5) & (v[1:] < .5))[0]
            if len(idx):
                k = idx[np.argmin(np.abs(s[idx]))]
                z = s[k] + (v[k] - .5) / max(v[k] - v[k + 1], 1e-6) * .5
                pts.append(c + z * n)
        if len(pts) < 8:
            lines.append((P0, d)); continue
        pts = np.array(pts); ctr = np.median(pts, 0)
        for _ in range(2):
            u = np.linalg.svd(pts - pts.mean(0))[2][0]
            r = (pts - pts.mean(0)) @ np.array([u[1], -u[0]])
            keep = np.abs(r) <= max(2.5 * 1.4826 * np.median(np.abs(r)), .5)
            if keep.sum() < 6:
                break
            pts = pts[keep]
        lines.append((pts.mean(0), np.linalg.svd(pts - pts.mean(0))[2][0]))
    out = []
    for i in range(4):
        (c1, d1), (c2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-3:
            out.append(a[i]); continue
        s = np.linalg.solve(A, c2 - c1)
        out.append(c1 + s[0] * d1)
    return (np.array(out) + .5) / S


def run_train(tag="", ep=25, seed=0, bs=48, V=3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    torch.cuda.set_per_process_memory_fraction(0.5)
    lut, lo, hi, q = CR.get_lut()
    g = Q.groups(); val = set(open(os.path.join(HERE, "val_ids.txt")).read().split())
    allid = sorted(os.path.basename(f)[:-4] for f in os.listdir(os.path.join(Q.TRAIN, "IR", "image")))
    tr = [i for i in allid if i not in val]
    imgs, items = CR.load_views(tr, lut, lo, hi, q, rng, V)
    vimgs, vitems = CR.load_views(sorted(val), lut, lo, hi, q, np.random.default_rng(12345), 1)
    vrng = np.random.default_rng(12345)
    vs = [Q.sample(vimgs, it, vrng, aug=False) for it in vitems[:1500]]
    S = Q.S
    vs = [(CR.three(c), target_mask(t, S)) for c, t in vs]
    print("訓練 %d 片、驗證 %d 片、裁切 %d" % (len(items), len(vs), S), flush=True)
    net = SegNet().cuda()
    lr = 3e-4
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    steps = ep * (len(items) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=.05)
    out = os.path.join(HERE, "runs", "cseg%s" % tag); log = open(out + ".log", "w", encoding="utf-8")
    best = 1e9

    def loss_fn(lg, y):
        p = torch.sigmoid(lg)
        dice = 1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)
        return F.binary_cross_entropy_with_logits(lg, y) + dice.mean()
    for e in range(ep):
        net.train(); perm = rng.permutation(len(items)); tl = []; t1 = time.time()
        for b in range(len(items) // bs):
            batch = []
            for j in perm[b * bs:(b + 1) * bs]:
                k, x = items[j]
                c, t = Q.sample(imgs, (k + int(rng.integers(V)), x), rng)
                batch.append((CR.three(c), target_mask(t, S)))
            x = Q.to_tensor([c for c, _ in batch], "cuda"); y = torch.from_numpy(np.stack([m for _, m in batch])).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(x)
            loss = loss_fn(lg.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); tl.append(loss.item())
        net.eval(); vl = []
        with torch.no_grad():
            for b in range(0, len(vs), 128):
                x = Q.to_tensor([c for c, _ in vs[b:b + 128]], "cuda"); y = torch.from_numpy(np.stack([m for _, m in vs[b:b + 128]])).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = net(x)
                vl.append(loss_fn(lg.float(), y).item())
        vl = float(np.mean(vl))
        rec = {"ep": e + 1, "train": round(float(np.mean(tl)), 5), "val": round(vl, 5), "sec": round(time.time() - t1)}
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if vl < best:
            best = vl; torch.save(net.state_dict(), out + ".pt")
    print("最佳 val %.5f → %s.pt" % (best, out))


def load_seg(tag):
    import re
    net = SegNet(pretrained=False)
    net.load_state_dict(torch.load(os.path.join(HERE, "runs", "cseg%s.pt" % tag), map_location="cpu"))
    m = re.search(r"_s(\d+)", tag)
    net.S = int(m.group(1)) if m else 128
    return net.to(Q.DEV).eval()


@torch.no_grad()
def seg_refine(net, img, polys):
    """polys → 四邊形：先用起始框建座標框、分割、四邊擬合。"""
    S = net.S; out = []; fr, crops = [], []
    for p in polys:
        c, u, v = Q.frame(np.asarray(p, np.float64)); fr.append((c, u, v)); crops.append(Q.warp(img, c, u, v, S))
    probs = []
    for b in range(0, len(crops), 128):
        x = Q.to_tensor(crops[b:b + 128], Q.DEV)
        with torch.autocast(Q.DEV, dtype=torch.bfloat16):
            probs.append(torch.sigmoid(net(x).float()).cpu().numpy())
    probs = np.concatenate(probs) if probs else np.zeros((0, S, S))
    start = (np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) / Q.K) + .5
    for n, (c, u, v) in enumerate(fr):
        t = fit_quad(probs[n].astype(np.float32), start)
        out.append(Q.from_ab((t - .5) * Q.K, c, u, v))
    return out


def run_val(tag):
    import official_metric as M
    from color_fgfix import trim
    from geom_fg_refine_val import poly_v2, THR, load_gt
    lut, lo, hi, q = CR.get_lut()
    ids = sorted(open(os.path.join(HERE, "val_ids.txt")).read().split())
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb")); g = Q.groups()
    net = load_seg(tag); kp = [[CR.load_col(t)] for t in ("", "_s192")]
    acc = collections.defaultdict(lambda: np.zeros(4))
    for i in ids:
        polys = [p for p in (poly_v2(o["xy"], "IR") for o in raw.get(("IR", i), []) if o["conf"] >= THR[o["label"]]) if p]
        if not polys:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg")); G = [M.to_poly(x) for x in load_gt("IR", i)]
        sim = CR.sim_color(img, CR.gt_polys("IR", i), lut, lo, hi, q)
        base = [p for p in trim(sim, polys, .5, False) if p is not None]
        mc = CR.maxchan(sim); arr = [np.asarray(p, float) for p in base]
        sg = seg_refine(net, mc, arr); k = Q.refine_groups(kp, mc, arr)
        mix = [(a + b) / 2 for a, b in zip(sg, k)]
        for nm, pl in (("舊裁切", base), ("分割式", [p.tolist() for p in sg]), ("四角點", [p.tolist() for p in k]), ("平均", [p.tolist() for p in mix])):
            r, s = M.tiou_image([M.to_poly(p) for p in pl], G)
            for key in ("全部", "G02" if g.get(i) == "G02" else "其他"):
                acc[(key, nm)] += [r, s, len(G), len(pl)]
    f1 = lambda a: 2 * (a[0] / a[2]) * (a[1] / a[3]) / (a[0] / a[2] + a[1] / a[3])
    for key in ("全部", "G02", "其他"):
        print("%-5s %s" % (key, "  ".join("%s %.4f" % (nm, f1(acc[(key, nm)])) for nm in ("舊裁切", "分割式", "四角點", "平均"))))


def run_apply(tag, base, out, blend):
    from shapely.geometry import Polygon

    def P(p):
        x = Polygon(p)
        return x if x.is_valid else x.buffer(0)
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    nets = [load_seg(t) for t in tag.split(",")]; kp = [[CR.load_col("" if t == "_" else t)] for t in blend.split(",")] if blend else None
    keys, refs = [], {}
    for k in sorted(S):
        if "/IR/" not in k or not S[k]:
            continue
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        if not is_color(img):
            continue
        keys.append(k); mc = CR.maxchan(img); arr = [np.asarray(o["points"], np.float64) for o in S[k]]
        rs = [seg_refine(n, mc, arr) for n in nets]
        sg = [sum(r[i] for r in rs) / len(rs) for i in range(len(arr))]
        if kp:
            kk = Q.refine_groups(kp, mc, arr); sg = [(a + b) / 2 for a, b in zip(sg, kk)]
        refs[k] = sg
    d0, r0 = [], []
    for k in keys:
        for o, b in zip(S[k], refs[k]):
            A, B = P(o["points"]), P(b)
            if A.area > 0 and B.area > 0:
                d0.append((B.centroid.x - A.centroid.x, B.centroid.y - A.centroid.y)); r0.append(B.area / A.area)
    med = np.median(np.array(d0), 0); gr = float(np.median(r0))
    print("拿掉全域平移 dx %+.3f dy %+.3f；全域面積比 %.4f" % (med[0], med[1], gr))
    st = collections.Counter(); ious = []
    for k in keys:
        new = []
        for o, b in zip(S[k], refs[k]):
            A, B = P(o["points"]), P(Q.scale_poly(b, 1 / np.sqrt(gr)) - med)
            pts = Q.scale_poly(b, 1 / np.sqrt(gr)) - med
            i = A.intersection(B).area if B.area > 0 else 0; iou = i / (A.area + B.area - i + 1e-9)
            if B.is_valid and B.area > 0 and iou >= .7 and .8 <= B.area / max(A.area, 1e-9) <= 1.25:
                st["refined"] += 1; ious.append(iou)
                new.append(dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in pts]))
            else:
                st["kept"] += 1; new.append(o)
        S[k] = new
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s；和原框 IoU 平均 %.4f → %s（SHA-256 %s）" % (dict(st), np.mean(ious), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "train":
        run_train(o.get("tag", ""), int(o.get("ep", 25)), int(o.get("seed", 0)), int(o.get("bs", 48)))
    elif sys.argv[1] == "val":
        run_val(o.get("tag", ""))
    else:
        run_apply(o.get("tag", ""), o.get("base", "FINAL_submission_regrid_all.json"), o.get("out", "submission_TC_colqU.json"), o.get("blend", ""))
