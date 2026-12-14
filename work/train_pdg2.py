# -*- coding: utf-8 -*-
"""palette-DG 第二版（11/7）：配方照 train_pdg.py（排行榜驗證過，選片最有效的方法之一），只換第二個視角的來源。
舊版：灰階訓練圖用測試調色盤重新上色再轉回灰階（work/color_val）。新版：color_refine.sim_color —— 上色、依標註塗黑、JPEG 4:2:0、gamma 與冷帶，
這個模擬讓彩色外框模型第一次在排行榜上贏（0.8864 → 0.8887）。轉回灰階和測試圖完全相同（normalize_ir），分類器的輸入格式不變。
用法：
  python train_pdg2.py views        產生模擬視角 → runs/pdg2_views.npz
  python train_pdg2.py xval [excl=G04] [seed=101]   留出一個場地：每輪看灰階與模擬視角的 AP，檢查穩定度與過擬合
  python train_pdg2.py train [seeds=101,202,303]    全資料 → runs/pdg2_all_s<seed>.pt
  python train_pdg2.py score        彩色測試面板 → side_pdg2.json（給 fs_eval.py 篩選）
"""
import glob, json, math, os, random, sys, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import hotspot_cls as H
from train_pdg import augment_view, ARCH, EPOCHS, LR, BATCH, CONS_W

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VIEWS = os.path.join(HERE, "runs", "pdg2_views.npz")
V = 2


def run_views():
    import color_refine as CR
    from ir_color import normalize_ir
    H.set_crop(64, 96); H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    lut, lo, hi, q = CR.get_lut()
    rng = np.random.default_rng(2026); out = [[] for _ in range(V)]; t0 = time.time()
    fs = sorted(glob.glob(os.path.join(H.SRC, "label", "*.json")))
    for n, f in enumerate(fs):
        i = os.path.splitext(os.path.basename(f))[0]
        d = json.load(open(f, encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        img = cv2.imdecode(np.fromfile(os.path.join(H.SRC, "image", i + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        for v in range(V):
            sim = CR.sim_color(img, [s["points"] for s in shapes], lut, lo, hi, q, rng)
            gray = cv2.cvtColor(normalize_ir(sim), cv2.COLOR_BGR2GRAY)
            med, std = H.image_stats(gray, [s["points"] for s in shapes])
            out[v].extend(np.float16(H.make_input(gray, s["points"], med, std)) for s in shapes)
        if n % 100 == 0:
            print(n, len(fs), "%.0f s" % (time.time() - t0), flush=True)
    X = np.stack([np.stack(o) for o in out])
    if X.shape[1] != len(y):
        raise SystemExit("視角數量和 load_dataset 不符：%d vs %d" % (X.shape[1], len(y)))
    np.savez(VIEWS, X=X)
    print("完成 %s，%.0f s" % (X.shape, time.time() - t0), flush=True)


def fit(Xg, Xs, y, idx, seed, valid=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
    yy = y[idx]; pos = (yy == 1).sum(); neg = (yy == 0).sum()
    wts = np.where(yy == 1, 8.0, 1.0); wts = wts / wts.sum()
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos / 4.0], device="cuda"))
    model = H.build_model(ARCH).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * math.ceil(len(idx) / BATCH))
    for ep in range(EPOCHS):
        model.train(); chosen = np.random.choice(idx, size=len(idx), p=wts); tot = 0.0
        for b in range(0, len(chosen), BATCH):
            ix = chosen[b:b + BATCH]
            vs = np.random.randint(V, size=len(ix))
            xb = torch.from_numpy(np.concatenate([np.stack([augment_view(np.array(Xg[i], np.float32)) for i in ix]),
                                                  np.stack([augment_view(np.array(Xs[v, i], np.float32)) for v, i in zip(vs, ix)])])).cuda()
            yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lo = model(xb).squeeze(1).float()
            lg, lc = lo[:len(ix)], lo[len(ix):]
            loss = 0.5 * (lossf(lg, yb) + lossf(lc, yb)) + CONS_W * F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tot += float(loss.detach()) * len(ix)
        msg = "seed %d epoch %d loss %.4f" % (seed, ep + 1, tot / len(chosen))
        if valid is not None:
            from sklearn.metrics import average_precision_score as AP
            va = valid
            n = int(y[va].sum())
            for nm, X_ in (("灰階", Xg[va]), ("模擬", np.array(Xs[0, va], np.float32))):
                p = H.predict(model, np.array(X_, np.float32))
                top = np.argsort(-p)[:n]
                msg += "｜%s AP %.3f、前 %d 命中 %d" % (nm, AP(y[va], p), n, int(y[va][top].sum()))
        print(msg, flush=True)
    return model


def run_xval(excl, seed):
    import quad_refine as Q
    torch.cuda.set_per_process_memory_fraction(0.6)
    H.set_crop(64, 96); H.set_margin(0)
    Xg, y, ids = H.load_dataset(); Xs = np.load(VIEWS)["X"]
    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    g = Q.groups(); grp = np.array([g.get(str(i), "?") for i in ids])
    va = np.where(grp == excl)[0]; tr = np.where(grp != excl)[0]
    print("留出 %s：%d 片、%d 正樣本；訓練 %d 片、%d 正樣本" % (excl, len(va), y[va].sum(), len(tr), y[tr].sum()), flush=True)
    fit(Xg, Xs, y, tr, seed, va)


def run_train(seeds):
    torch.cuda.set_per_process_memory_fraction(0.6)
    H.set_crop(64, 96); H.set_margin(0)
    Xg, y, ids = H.load_dataset(); Xs = np.load(VIEWS)["X"]
    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    idx = np.arange(len(y))
    for seed in seeds:
        m = fit(Xg, Xs, y, idx, seed)
        torch.save(m.state_dict(), os.path.join(HERE, "runs", "pdg2_all_s%d.pt" % seed))
        del m; torch.cuda.empty_cache()
    print("done", seeds, flush=True)


def run_score(seeds):
    H.set_crop(64, 96); H.set_margin(0)
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    ms = {}
    for s in seeds:
        m = H.build_model(ARCH); m.load_state_dict(torch.load(os.path.join(HERE, "runs", "pdg2_all_s%d.pt" % s), map_location="cpu", weights_only=True)); ms[str(s)] = m.cuda().eval()
    values = {}
    for k, v in d.items():
        js = [j for j, o in enumerate(v) if o.get("color")]
        if not js:
            continue
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [v[j]["points"] for j in js])
        X = np.stack([H.make_input(gray, v[j]["points"], med, std) for j in js])
        P = {s: H.predict(m, X) for s, m in ms.items()}
        for a, j in enumerate(js):
            values["%s|%d" % (k, j)] = {s: round(float(P[s][a]), 6) for s in ms}
    json.dump({"sets": list(ms), "values": values}, open(os.path.join(HERE, "side_pdg2.json"), "w", encoding="utf-8"))
    a = np.array([list(x.values()) for x in values.values()])
    print("彩色面板 %d 片；seed 間相關 %s" % (len(values), np.round(np.corrcoef(a.T), 3).tolist()), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    seeds = [int(x) for x in o.get("seeds", "101,202,303").split(",")]
    {"views": run_views, "xval": lambda: run_xval(o.get("excl", "G04"), int(o.get("seed", 101))), "train": lambda: run_train(seeds), "score": lambda: run_score(seeds)}[sys.argv[1]]()
