# -*- coding: utf-8 -*-
"""接縫證據校準（11/18；A 雙片框拆分在 Public +0.0000529 → 找 A 漏掉的雙片框）。
A 只用「格子證據」（隔壁那排同寬度內是兩片），隔壁也錯 / 沒有隔壁時就漏掉。這裡改看影像本身：
把框沿長邊方向取亮度剖面（垂直長邊的整條線平均），兩片面板之間有接縫（框架 / 縫隙）→ 剖面在 1/2 處有明顯的峰或谷。
接縫分數 = |剖面在中點 ±4% 內的極值 − 剖面 25%～75% 中位| / 剖面標準差（取峰、谷中較大者，逐張圖亮度標準化）。
校準：訓練集 GT
  正例 = 相鄰兩片 GT 面板的聯集外接四邊形（= 人工合成的雙片框），接縫在中點；
  負例 = 單片 GT 面板（中點處通常沒有面板間接縫，但可能有電池格線）。
輸出各影像類別的 AUC 與「精確度 ≥ 95% 的門檻」，給 split_seam.py 用。
用法：python seam_calib.py → seam_calib.json
"""
import collections, json, os, random, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from grid_smooth import order
from edge_share import pairs_of


def profile(img, Q, n=64, m=24):
    """Q = TL,TR,BR,BL；沿長邊取 n 點、每點沿短邊取 m 點平均 → 長度 n 的剖面。"""
    TL, TR, BR, BL = [np.asarray(p, np.float32) for p in Q]
    if np.linalg.norm(TR - TL) < np.linalg.norm(BL - TL):   # 長邊 = TL→BL
        TL, TR, BR, BL = TL, BL, BR, TR
    t = (np.arange(n) + 0.5) / n
    s = (np.arange(m) + 0.5) / m * 0.8 + 0.1                # 短邊只取中間 80%，避開框邊
    A = TL[None, None] + (TR - TL)[None, None] * t[:, None, None] + (BL - TL)[None, None] * s[None, :, None]
    v = cv2.remap(img, A[..., 0].astype(np.float32), A[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    return v.mean(1)


def seam_score(img, Q, frac=0.5):
    p = profile(img, Q)
    n = len(p)
    c = int(round(frac * n)); w = max(1, int(round(0.04 * n)))
    core = p[max(0, c - w): c + w + 1]
    ref = np.median(p[int(0.25 * n): int(0.75 * n)])
    sd = p[int(0.1 * n): int(0.9 * n)].std() + 1e-3
    return float(max(core.max() - ref, ref - core.min()) / sd)


def gray(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    return im.astype(np.float32)


def kind_of(mod, img_path):
    if mod == "EO":
        return "EO"
    im = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
    b, g, r = [im[..., i].astype(int) for i in range(3)]
    return "IRcol" if (np.abs(b - g) + np.abs(g - r)).mean() > 8 else "IRgray"


def main():
    rng = random.Random(0)
    res = collections.defaultdict(lambda: {"pos": [], "neg": []})
    base = os.path.join(ROOT, "9_16_train_set", "train")
    # 訓練 IR 全是灰階 → 彩色用 color_val（同一批訓練 IR 轉成偽彩色，標註相同）
    for mod, imdir, force in (("EO", os.path.join(base, "EO", "image"), None), ("IR", os.path.join(base, "IR", "image"), None),
                              ("IR", os.path.join(HERE, "color_val", "IR"), "IRcol")):
        names = sorted(os.listdir(os.path.join(base, mod, "label")))
        rng.shuffle(names)
        for fn in names[:220]:
            d = json.load(open(os.path.join(base, mod, "label", fn), encoding="utf-8"))
            ip = os.path.join(imdir, fn[:-5] + ".jpg")
            if not os.path.exists(ip):
                continue
            Qs = [order(s["points"]) for s in d["shapes"] if s["label"] == "solar_panel" and len(s["points"]) == 4]
            if len(Qs) < 4:
                continue
            Qs = np.array(Qs, np.float32)
            img = gray(ip); kd = force or kind_of(mod, ip)
            for q in Qs[rng.sample(range(len(Qs)), min(15, len(Qs)))]:
                res[kd]["neg"].append(seam_score(img, q))
            prs = list(pairs_of(Qs)); rng.shuffle(prs)
            for a, b, t in prs[:15]:
                A, B = Qs[a], Qs[b]
                # 聯集四邊形：a 的兩個外側角 + b 的兩個外側角（right 鄰居：a 的 TL/BL + b 的 TR/BR；down：a 的 TL/TR + b 的 BR/BL）
                U = np.array([A[0], B[1], B[2], A[3]]) if t == "R" else np.array([A[0], A[1], B[2], B[3]])
                res[kd]["pos"].append(seam_score(img, U))
    from hotspot_cls import auc
    out = {}
    for kd, r in res.items():
        p, n = np.array(r["pos"]), np.array(r["neg"])
        y = np.r_[np.ones(len(p)), np.zeros(len(n))]; s = np.r_[p, n]
        a = auc(y, s)
        # 精確度 ≥ 95% 的最低門檻（假設候選中真雙片比例 = 1/2；實際比例更低時要更嚴）
        thr = None
        for t in np.sort(np.unique(s)):
            tp, fp = (p >= t).sum(), (n >= t).sum()
            if tp + fp and tp / (tp + fp) >= 0.95:
                thr = float(t); break
        out[kd] = dict(n_pos=len(p), n_neg=len(n), auc=round(float(a), 4), thr95=thr,
                       recall_at_thr=round(float((p >= thr).mean()), 3) if thr is not None else None,
                       pos_med=round(float(np.median(p)), 2), neg_med=round(float(np.median(n)), 2),
                       neg_p99=round(float(np.percentile(n, 99)), 2))
        print(kd, out[kd])
    json.dump(out, open(os.path.join(HERE, "seam_calib.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
