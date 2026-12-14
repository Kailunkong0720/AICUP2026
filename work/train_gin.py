# -*- coding: utf-8 -*-
"""GIN + IPA 單來源泛化的 hotspot 判斷者（11/5）。
參考醫學影像的單來源泛化：Ouyang et al., CSDG（arXiv 2111.12525）用隨機淺層卷積（GIN）製造未知的亮度 / 紋理對應，
再用平滑的隨機圖（IPA）在同一張圖內混合兩種對應；腹部 CT→MRI 這種沒看過目標域的情況最有效。對應到我們：只有灰階標註、測試是彩色。
和 palette-DG（train_pdg.py，排行榜驗證有新資訊）的配方相同，只多第三個視角：
灰階 / 調色盤重新上色 / GIN+IPA，三個視角各算 BCE，加 0.08 × 預測一致性。
和原論文的差別：hotspot 的核心就是「熱 = 亮」，所以隨機卷積後若和原圖負相關就翻回來（保留極性）。
用法：
  python train_gin.py train excl=G04 gin=1 seed=101 tag=G04   → 留一組驗證：每輪印出留出組的 AP / 命中（灰階、重新上色各一）
  python train_gin.py train gin=1 seed=101                    → 全資料 runs/gin_all_s101.pt
  python train_gin.py score tags=gin_all_s101,gin_all_s202 out=side_color_gin.json   → 真實彩色測試面板評分
  python train_gin.py eval side=side_color_gin.json           → 已知面板 AUC、換片篩選（和隨機、hot_pdg 比較）
"""
import csv, json, math, os, random, sys
import numpy as np
import torch
import torch.nn.functional as F
import hotspot_cls as H
from train_pdg import augment_view, ARCH, EPOCHS, LR, BATCH, CONS_W

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.environ.get("PV_VIEWS", __import__("ext_path").dev(r"D:\codextaiyang\cache\pv_color_panel_views_v1.npz"))


def random_map(c, layers=4, width=2):
    """一批 (N,1,H,W)、已標準化的切圖 → 每片用自己的隨機淺層卷積（Ouyang GIN），輸出標準化且和輸入同極性。"""
    N, _, h, w = c.shape
    y = c.reshape(1, N, h, w); ci = 1
    for l in range(layers):
        co = 1 if l == layers - 1 else width
        ks = random.choice((1, 3))
        y = F.conv2d(y, torch.randn(N * co, ci, ks, ks, device=c.device), padding=ks // 2, groups=N)
        if l < layers - 1:
            y = F.leaky_relu(y, .2)
        ci = co
    y = y.reshape(N, 1, h, w)
    y = (y - y.mean((2, 3), keepdim=True)) / (y.std((2, 3), keepdim=True) + 1e-4)
    return y * (y * c).mean((2, 3), keepdim=True).sign()


def gin_ipa(x):
    """x = make_input 的三通道 (N,3,H,W)；只對亮度通道做 GIN+IPA，再由新亮度推回另外兩個通道（和 make_input 同定義）。"""
    N, _, h, w = x.shape; c = x[:, 2:3]
    mu, sd = c.mean((2, 3), keepdim=True), c.std((2, 3), keepdim=True) + 1e-4
    z = (c - mu) / sd
    g1, g2 = random_map(z), random_map(z)
    b = F.interpolate(torch.rand(N, 1, 6, 4, device=x.device), size=(h, w), mode="bilinear", align_corners=True)   # IPA：平滑的混合圖
    g = g1 * b + g2 * (1 - b)
    a = torch.rand(N, 1, 1, 1, device=x.device)
    g = a * g + (1 - a) * z
    g = g / (g.std((2, 3), keepdim=True) + 1e-4)
    c2 = (mu + sd * g).clamp(0, 1.2)
    z0 = x[:, 0:1]
    ratio = z0.std((2, 3), keepdim=True) / sd
    local = c2 - c2.flatten(1).median(1).values.reshape(N, 1, 1, 1)
    local = local / (local.abs().flatten(1).max(1).values.reshape(N, 1, 1, 1) + 1e-3)
    return torch.cat([(z0 + (c2 - c) * ratio).clamp(-3, 3), local, c2], 1)


def groups_of(ids):
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    return np.array([grp.get(str(i), "?") for i in ids])


def report(model, X, y, name):
    from sklearn.metrics import average_precision_score as AP
    with torch.no_grad():
        p = H.predict(model, X.astype(np.float32))        # 重新上色快取是 float16
    n = int(y.sum()); hits = int(y[np.argsort(-p)[:n]].sum())
    return "%s AP %.3f 前%d命中 %d" % (name, AP(y, p), n, hits)


def train(seed, gin, excl, tag):
    torch.cuda.set_per_process_memory_fraction(0.45)
    H.set_crop(64, 96); H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    c = np.load(CACHE, allow_pickle=False)
    Xc, yc, idc = c["X_color"], c["y"], c["ids"]
    assert np.array_equal(y.astype(np.uint8), yc) and np.array_equal(ids.astype(str), idc.astype(str)), "views misaligned"
    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    grp = groups_of(ids)
    held = np.isin(grp, excl) if excl else np.zeros(len(y), bool)
    idx = np.where(~held)[0]; yy = y[idx]
    wts = np.where(yy == 1, 8.0, 1.0); wts /= wts.sum()
    print("訓練 %d 片（hotspot %d）；留出 %s %d 片（hotspot %d）" % (len(idx), yy.sum(), excl, held.sum(), y[held].sum()), flush=True)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(yy == 0).sum() / (yy == 1).sum() / 4.0], device="cuda"))
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
    model = H.build_model(ARCH).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * math.ceil(len(idx) / BATCH))
    for ep in range(EPOCHS):
        model.train(); chosen = np.random.choice(idx, size=len(idx), p=wts); tot = 0.0
        for b in range(0, len(chosen), BATCH):
            ix = chosen[b:b + BATCH]
            vg = torch.from_numpy(np.stack([augment_view(Xg[i]) for i in ix])).cuda()
            vc = torch.from_numpy(np.stack([augment_view(Xc[i]) for i in ix])).cuda()
            views = [vg, vc]
            if gin:
                pick = torch.rand(len(ix), 1, 1, 1, device=vg.device) < .5     # GIN 的來源：灰階或重新上色各一半
                views.append(gin_ipa(torch.where(pick, vg, vc)))
            yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lo = model(torch.cat(views)).squeeze(1).float()
            lo = lo.chunk(len(views))
            loss = sum(lossf(l, yb) for l in lo) / len(lo) + CONS_W * sum(F.smooth_l1_loss(torch.sigmoid(lo[0]), torch.sigmoid(l)) for l in lo[1:])
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tot += float(loss.detach()) * len(ix)
        msg = "ep %d loss %.4f" % (ep + 1, tot / len(chosen))
        if held.any():
            msg += "｜" + report(model, Xg[held], y[held], "灰階") + "｜" + report(model, Xc[held], y[held], "重新上色")
        print(msg, flush=True)
    out = os.path.join(HERE, "runs", "gin_%s_s%d.pt" % (tag, seed))
    torch.save(model.state_dict(), out)
    print("存檔", out, flush=True)


def score(tags, out):
    import color_pu as CP
    H.set_crop(64, 96); H.set_margin(0)
    I = CP.base_info(); keys, by, d = I["keys"], I["by"], I["d"]
    ms = []
    for t in tags:
        m = H.build_model(ARCH); m.load_state_dict(torch.load(os.path.join(HERE, "runs", t + ".pt"), map_location="cpu", weights_only=True)); ms.append(m.cuda().eval())
    res = {}
    for k, js in by.items():
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        allj = [j for j, o in enumerate(d[k]) if o.get("color")]
        med, std = H.image_stats(gray, [d[k][j]["points"] for j in allj])
        X = np.stack([H.make_input(gray, d[k][j]["points"], med, std) for j in js])
        with torch.no_grad():
            P = np.mean([H.predict(m, X) for m in ms], 0)
        for j, s in zip(js, P):
            res["%s|%d" % (k, j)] = round(float(s), 6)
    json.dump(res, open(os.path.join(HERE, out), "w", encoding="utf-8"))
    print("評分 %d 片（%d 個模型）→ %s" % (len(res), len(ms), out))


def evaluate(side):
    import color_pu as CP
    from hotspot_cls import auc
    I = CP.base_info(); keys, mrank, d = I["keys"], I["mrank"], I["d"]
    idx = {kj: n for n, kj in enumerate(keys)}
    kf = set().union(*[f for f, _ in I["groups"].values()]); kt = set().union(*[t for _, t in I["groups"].values()])
    lab = kt ^ kf
    fields = {}
    for s in side.split(","):
        v = json.load(open(os.path.join(HERE, s), encoding="utf-8"))
        fields[s.replace("side_color_", "").replace(".json", "")] = np.array([v["%s|%d" % kj] for kj in keys])
    for f in ("hot_pdg", "an_knn", "hot_cc", "q38_avg3"):
        fields[f] = np.array([d[k][j][f] for k, j in keys], float)
    fields["random"] = np.random.RandomState(0).rand(len(keys))
    print("已知面板 AUC（主版本名次區間內）")
    bands = ((600, 1400), (790, 1400))
    for n, v in fields.items():
        row = []
        for lo, hi in bands:
            jj = [idx[x] for x in lab if x in idx and lo <= mrank[idx[x]] <= hi]
            yy = np.array([keys[i] in kt for i in jj], int); row.append("%.3f" % auc(yy, v[jj]))
        for g, (F_, T_) in I["groups"].items():
            jj = [idx[x] for x in (F_ ^ T_) if x in idx]
            yy = np.array([keys[i] in T_ for i in jj], int)
            row.append("%s %.3f" % (g, auc(yy, v[jj])) if 0 < yy.sum() < len(yy) else "%s -" % g)
        print("%-12s %s" % (n, "  ".join(row)))
    rnd = []
    for sd in range(20):
        sw = CP.swap_screen(I, np.random.RandomState(sd).rand(len(keys)))
        a, b = {x for _, x in sw}, {x for x, _ in sw}; rnd.append((len(sw), len(a & kf), len(a & kt), len(b & kt), len(b & kf)))
    print("\n換片篩選（保護前 790、池 1,400、K=30）\n%-12s 換 %4.1f 對：進假 %4.1f 進真 %4.1f；出真 %4.1f 出假 %4.1f" % (("random×20",) + tuple(np.mean(rnd, 0))))
    for n, v in fields.items():
        if n == "random":
            continue
        sw = CP.swap_screen(I, v); a, b = {x for _, x in sw}, {x for x, _ in sw}
        net = .1 * len(a & kf) + .45 * len(a & kt) - .45 * len(b & kt) - .1 * len(b & kf)
        print("%-12s 換 %4d 對：進假 %4d 進真 %4d；出真 %4d 出假 %4d｜已知部分淨 TP %+.1f（未知 %d 片）" % (n, len(sw), len(a & kf), len(a & kt), len(b & kt), len(b & kf), net, 2 * len(sw) - len(a & (kf | kt)) - len(b & (kf | kt))))
    names = list(fields)
    print("\n和其他判斷者的排名相關：")
    for n in names[:len(side.split(","))]:
        print(n, "  ".join("%s %.2f" % (m, np.corrcoef(CP.rank01(fields[n]), CP.rank01(fields[m]))[0, 1]) for m in names if m != n))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "train":
        ex = [g for g in o.get("excl", "").split(",") if g]
        train(int(o.get("seed", 101)), int(o.get("gin", 1)), ex, o.get("tag", "all"))
    elif sys.argv[1] == "score":
        score(o["tags"].split(","), o["out"])
    else:
        evaluate(o["side"])
