# -*- coding: utf-8 -*-
"""conan-gpu 11/27：外部判斷者在「訓練 IR 以測試調色盤上色」上的真標籤驗證（只用 CPU）。
動機：排行榜反推的已知集對「只加」幾乎沒有預測力（HDTA 21–40 已知 0 真 / 14 假卻有加分；F3S_GATE 4 真 / 12 假卻扣分，見 conan_known_calib.py），
所以外部模型要先在有真標籤的資料上看：它是否能補 dt_peak 的不足。
資料：9_16_train_set/train/IR 的 1,046 張灰階圖、整片面板 hotspot 標籤；上色 = ir_color.colorize（測試調色盤、前景亮度拉伸；每張圖固定種子）。
分數（每片面板）：
  dt      = dt_peak（灰階；同 dt_gray_val.dt_for_dataset / dt_feats）
  pvhsd   = PV-HSD YOLO11m（Codex 訓練，best.pt）在上色圖上的面板內最強偵測信心
  hsa_r0  = HuggingFace thermal-pv-hotspots-assimilation 的 R0 頭（DINOv3-B/16，上色圖，同 conan_hsa_score.py）面板內最大 logit
驗證：gray_val 的三組場地（fold 0 = G02/G10/G06 遠拍密集、1 = G04 近拍、2 = G01/G03/G09/G08）與每個場地：AUC、AP；
      以及和 dt 的排名平均（w = 0.25 / 0.5）是否勝過 dt 單獨。外部模型都沒看過 AICUP 標籤，所以不需要交叉擬合。
用法：
  python conan_synth_color_val.py score=pvhsd     → runs/conan_synth_pvhsd.csv（含 dt）
  python conan_synth_color_val.py score=hsa       → runs/conan_synth_hsa.csv
  python conan_synth_color_val.py eval
"""
import csv, json, os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "9_16_train_set", "train", "IR")
RUNS = os.path.join(HERE, "runs")
PVHSD = __import__("ext_path").ext("pvhsd/pvhsd_local_hotspot_yolo11m_1024_group20_aug1.pt", r"D:\AICUP_ext\PV-HSD-2025\runs\pvhsd_local_hotspot_yolo11m_1024_group20_aug1\weights\best.pt")


def images():
    for jf in sorted(os.listdir(os.path.join(SRC, "label"))):
        if not jf.endswith(".json"):
            continue
        stem = jf[:-5]
        d = json.load(open(os.path.join(SRC, "label", jf), encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        img = cv2.imdecode(np.fromfile(os.path.join(SRC, "image", stem + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        yield stem, img, shapes


def colorized(stem, img):
    from ir_color import colorize
    seed = int.from_bytes(stem.encode()[-4:].rjust(4, b"0"), "little") % (2 ** 31)
    return colorize(img, np.random.RandomState(seed))       # BGR（調色盤和測試圖同順序，見 check）


def dt_peak(img, shapes):
    G = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); nb = img.astype(np.int32).sum(2) >= 30
    g0 = float(np.percentile(G[nb], 1)) if nb.any() else 0.0
    med, p98 = [], []
    for s in shapes:
        m = np.zeros(G.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(s["points"])).astype(np.int32)], 1)
        v = G[m.astype(bool)]
        med.append(np.median(v) if v.size else np.nan); p98.append(np.percentile(v, 98) if v.size else np.nan)
    med, p98 = np.array(med), np.array(p98); gn = np.nanmedian(med); den = max(gn - g0, 5.0)
    return np.nan_to_num((p98 - gn) / den, nan=-9)


def check_palette():
    """上色圖亮處的通道順序要和真實彩色測試圖一致（BGR）。"""
    t = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", "test", "IR", "image", "test_001.jpg"), np.uint8), 1)
    stem, img, _ = next(images()); c = colorized(stem, img)
    f = lambda a: a.reshape(-1, 3)[a.reshape(-1, 3).sum(1) > 500].mean(0)
    print("亮處平均 BGR：測試 %s、上色 %s" % (np.round(f(t)), np.round(f(c))), flush=True)
    # 通道順序錯（RGB/BGR 對調）時 R 通道會差 > 150；藍色差異來自測試圖白熱飽和區較多，不檢查
    assert abs(f(t)[2] - f(c)[2]) < 60 and abs(f(t)[1] - f(c)[1]) < 60, "調色盤通道順序不符"


def score_pvhsd():
    from ultralytics import YOLO
    check_palette()
    model = YOLO(PVHSD); rows = []; t0 = time.time()
    for n, (stem, img, shapes) in enumerate(images()):
        c = colorized(stem, img); dt = dt_peak(img, shapes)
        r = model.predict(source=c, imgsz=1024, conf=0.001, iou=0.7, max_det=500, device="cpu", verbose=False)[0]
        B = np.column_stack([r.boxes.xyxy.numpy(), r.boxes.conf.numpy()]) if r.boxes is not None and len(r.boxes) else np.zeros((0, 5))
        for i, s in enumerate(shapes):
            poly = np.asarray(s["points"], np.float32)
            v = [float(b[4]) for b in B if cv2.pointPolygonTest(poly, (float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2)), False) >= 0]
            v = sorted(v, reverse=True)
            rows.append(dict(image=stem, panel=i, label=int(s["label"] == "hotspot"), dt=round(float(dt[i]), 5), pvhsd=round(v[0], 5) if v else 0.0,
                             pvhsd_top3=round(float(np.mean(v[:3])), 5) if v else 0.0, pvhsd_cnt=round(sum(x >= 0.1 for x in v) + (v[0] if v else 0.0), 5)))
        if (n + 1) % 100 == 0:
            print("pvhsd %d 張（%.0f s）" % (n + 1, time.time() - t0), flush=True)
    write(rows, "conan_synth_pvhsd.csv")


def score_hsa():
    import torch
    import conan_hsa_score as S
    check_palette()
    torch.set_num_threads(max(4, (os.cpu_count() or 8) - 4))
    m = S.HSA(); rows = []; t0 = time.time()
    for n, (stem, img, shapes) in enumerate(images()):
        c = colorized(stem, img); h, w = c.shape[:2]; gh, gw = -(-h // S.CEL), -(-w // S.CEL)
        f0 = m.features(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), m.cfg["escala"], gh, gw)
        mp = m.logit("R0", m.proj(f0, "R0")).ravel()
        cy, cx = np.mgrid[0:gh, 0:gw]; cy = np.minimum(cy * S.CEL + S.CEL // 2, h - 1); cx = np.minimum(cx * S.CEL + S.CEL // 2, w - 1)
        for i, s in enumerate(shapes):
            poly = np.round(np.array(s["points"])).astype(np.int32)
            mj = np.zeros((h, w), np.uint8); cv2.fillPoly(mj, [poly], 1); idx = np.flatnonzero(mj[cy, cx].ravel())
            if idx.size == 0:
                p = poly.mean(0); idx = np.array([int(min(p[1] // S.CEL, gh - 1)) * gw + int(min(p[0] // S.CEL, gw - 1))])
            rows.append(dict(image=stem, panel=i, hsa_r0=round(float(mp[idx].max()), 5)))
        if (n + 1) % 50 == 0:
            print("hsa %d 張（%.0f s）" % (n + 1, time.time() - t0), flush=True)
    write(rows, "conan_synth_hsa.csv")


def write(rows, name):
    p = os.path.join(RUNS, name)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("→ %s（%d 片）" % (p, len(rows)), flush=True)


def evaluate():
    import hotspot_cls as H
    import quad_refine as Q
    from mix_scores import pct_rank
    R = list(csv.DictReader(open(os.path.join(RUNS, "conan_synth_pvhsd.csv"), encoding="utf-8")))
    hp = os.path.join(RUNS, "conan_synth_hsa.csv")
    hs = {(r["image"], r["panel"]): float(r["hsa_r0"]) for r in csv.DictReader(open(hp, encoding="utf-8"))} if os.path.exists(hp) else {}
    img = np.array([r["image"] for r in R]); y = np.array([int(r["label"]) for r in R])
    S = {"dt": np.array([float(r["dt"]) for r in R]), "pvhsd": np.array([float(r["pvhsd"]) for r in R])}
    for c in ("pvhsd_top3", "pvhsd_cnt"):
        if c in R[0]:
            S[c] = np.array([float(r[c]) for r in R])
    xp = os.path.join(RUNS, "pvpanel_all_xc.npy")
    if os.path.exists(xp):
        S["pvpanel"] = np.load(xp)
    if hs:
        S["hsa_r0"] = np.array([hs[(r["image"], r["panel"])] for r in R])
    folds = json.load(open(os.path.join(HERE, "folds.json"))); g = Q.groups(); site = np.array([g.get(i, "?") for i in img])

    def ap(yy, s):
        o = np.argsort(-s); prec = np.cumsum(yy[o]) / np.arange(1, len(o) + 1); return float((prec * yy[o]).sum() / max(yy.sum(), 1))
    print("%-22s %-28s %6s %6s %5s" % ("子集", "分數", "AUC", "AP", "正"))
    subsets = [("全部", np.ones(len(y), bool))] + [("fold %s" % k, np.isin(img, folds[k])) for k in ("0", "1", "2")] + \
              [("場地 %s" % s_, site == s_) for s_ in sorted(set(site)) if y[site == s_].sum() >= 5]
    for nm, m in subsets:
        if y[m].sum() == 0:
            continue
        cand = dict(S)
        for x in [k for k in S if k != "dt"]:
            for w in (0.25, 0.5):
                cand["dt+%s w%.2f" % (x, w)] = (1 - w) * pct_rank(S["dt"]) + w * pct_rank(S[x])
        for k, s in cand.items():
            print("%-22s %-28s %6.3f %6.3f %5d" % (nm, k, H.auc(y[m], s[m]), ap(y[m], s[m]), y[m].sum()))
        print()


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if "eval" in sys.argv[1:]:
        evaluate()
    elif o.get("score") == "pvhsd":
        score_pvhsd()
    elif o.get("score") == "hsa":
        score_hsa()
