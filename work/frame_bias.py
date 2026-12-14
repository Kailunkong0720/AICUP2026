# -*- coding: utf-8 -*-
"""彩色外框的分層偏差（11/7）。全域校準已接近到頂，這裡看偏差是否隨影像、位置、尺寸、亮度變化：
邊相對塗黑遮罩邊界的距離（offset_probe.edges_vs_fg）。遮罩來自標註，灰階 GT 的同一統計是對照組。
影像層級的超額離散 = √(影像中位數的變異 − 抽樣誤差²)。彩色明顯大於灰階 GT，才值得逐張校正。
用法：python frame_bias.py [base=FINAL_submission_colqP1.json] → work/frame_bias.txt、work/frame_bias.npz
"""
import collections, glob, json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from offset_probe import edges_vs_fg, imread, TRAIN
from build_fg_refined_submission import is_color

SIDES = "LRTB"
OUT = os.path.join(HERE, "frame_bias.txt")


def axis_ok(p):
    (_, _), (w, h), a = cv2.minAreaRect(np.asarray(p, np.float32))
    return min(abs(a), abs(a - 90), abs(a + 90)) <= 3


def collect(img, polys):
    """回傳每一邊的 (邊, 偏移, x, y, w, h, 亮度)"""
    H, W = img.shape[:2]; g = img.max(2); rows = []
    for p, lab in polys:
        if len(p) != 4 or not axis_ok(p):
            continue
        e = edges_vs_fg(img, p)
        if not e:
            continue
        a = np.asarray(p, float); x0, y0, x1, y1 = a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()
        b = float(g[int(y0):int(y1) + 1, int(x0):int(x1) + 1].mean())
        for s, v in e.items():
            rows.append((SIDES.index(s), v, ((x0 + x1) / 2 - W / 2) / W, ((y0 + y1) / 2 - H / 2) / H, x1 - x0, y1 - y0, b, lab))
    return rows


def summarize(name, frames, say):
    say("=== %s：%d 張" % (name, len(frames)))
    R = np.array([r[:7] for f in frames for r in f], float)
    for k, s in enumerate(SIDES):
        v = R[R[:, 0] == k]
        med, se = [], []
        for f in frames:
            x = np.array([r[1] for r in f if r[0] == k], float)
            if len(x) >= 6:
                x = x[np.abs(x - np.median(x)) < 3]
                if len(x) >= 6:
                    med.append(np.median(x)); se.append(1.2533 * (1.4826 * np.median(np.abs(x - np.median(x))) + .02) / np.sqrt(len(x)))
        med, se = np.array(med), np.array(se)
        sd = 1.4826 * np.median(np.abs(med - np.median(med)))
        ex = np.sqrt(max(sd ** 2 - np.mean(se ** 2), 0))
        A = np.c_[np.ones(len(v)), v[:, 2], v[:, 3], (v[:, 4] - np.median(v[:, 4])) / 10, (v[:, 5] - np.median(v[:, 5])) / 10, (v[:, 6] - np.median(v[:, 6])) / 50]
        keep = np.abs(v[:, 1] - np.median(v[:, 1])) < 3
        c, *_ = np.linalg.lstsq(A[keep], v[keep, 1], rcond=None)
        say("%s n=%6d 中位 %+.3f IQR %.3f｜影像 %3d 張：中位數離散 %.3f、抽樣誤差 %.3f、超額 %.3f｜趨勢（整張寬/高、每 10 px、每 50 亮度）x %+.3f y %+.3f w %+.3f h %+.3f 亮度 %+.3f" % (
            s, len(v), np.median(v[:, 1]), np.subtract(*np.percentile(v[:, 1], [75, 25])), len(med), sd, np.sqrt(np.mean(se ** 2)), ex, c[1], c[2], c[3], c[4], c[5]))


def main(base):
    lines = []

    def say(s):
        print(s, flush=True); lines.append(s)
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    frames = {}; hot = []; sol = []
    for k in sorted(S):
        if "/IR/" not in k or not S[k]:
            continue
        img = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        if not is_color(img):
            continue
        rows = collect(img, [(o["points"], o["label"]) for o in S[k]])
        frames[k] = rows
        hot += [r for r in rows if r[7] == "hotspot"]; sol += [r for r in rows if r[7] != "hotspot"]
    summarize("彩色 " + base, list(frames.values()), say)
    for name, rr in (("hotspot", hot), ("solar", sol)):
        say("%s：" % name + "  ".join("%s %+.3f" % (s, np.median([r[1] for r in rr if r[0] == i])) for i, s in enumerate(SIDES)))
    gray = []
    ids = open(os.path.join(HERE, "val_ids.txt")).read().split()
    for i in ids:
        f = os.path.join(TRAIN, "IR", "label", i + ".json")
        if not os.path.exists(f):
            continue
        img = imread(os.path.join(TRAIN, "IR", "image", i + ".jpg"))
        d = json.load(open(f, encoding="utf-8"))
        rows = collect(img, [(s["points"], s["label"]) for s in d["shapes"] if len(s["points"]) == 4])
        if rows:
            gray.append(rows)
    summarize("灰階 GT（留出圖）", gray, say)
    eo = []
    for i in ids:
        f = os.path.join(TRAIN, "EO", "label", i + ".json")
        if not os.path.exists(f):
            continue
        img = imread(os.path.join(TRAIN, "EO", "image", i + ".jpg"))
        d = json.load(open(f, encoding="utf-8"))
        rows = collect(img, [(s["points"], s["label"]) for s in d["shapes"] if len(s["points"]) == 4])
        if rows:
            eo.append(rows)
    if eo:
        summarize("EO GT（留出圖）", eo, say)
    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    # 彩色每張的四邊中位數，給後續校正用
    keys = sorted(frames); M = np.full((len(keys), 4), np.nan); N = np.zeros((len(keys), 4), int)
    for a, k in enumerate(keys):
        for j in range(4):
            x = np.array([r[1] for r in frames[k] if r[0] == j], float)
            N[a, j] = len(x)
            if len(x):
                M[a, j] = np.median(x)
    np.savez(os.path.join(HERE, "frame_bias.npz"), keys=np.array(keys), med=M, n=N)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_colqP1.json"))
