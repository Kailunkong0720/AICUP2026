# -*- coding: utf-8 -*-
"""在驗證集上估分並調各類別的 confidence 門檻。

官方 TIoU / BERTScore 評測程式尚未公布，這裡用近似：
  定位：IoU >= 0.5 一對一貪婪配對，各類別算 F1 再平均
  文字：配對到的異常，以字元 bigram F1 近似語意相似度
輸出 thresholds.json 給 build_submission.py 用。
"""
import json, os
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IOU_THR = 0.5


def poly(pts):
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)


def iou(a, b):
    inter = a.intersection(b).area
    u = a.area + b.area - inter
    return inter / u if u > 0 else 0.0


def bigram_f1(a, b):
    A = [a[i:i + 2] for i in range(len(a) - 1)]
    B = [b[i:i + 2] for i in range(len(b) - 1)]
    if not A or not B:
        return 0.0
    common = sum(min(A.count(g), B.count(g)) for g in set(A))
    p, r = common / len(A), common / len(B)
    return 2 * p * r / (p + r) if p + r else 0.0


def load_gt(keys):
    gt = {}
    for k in keys:
        _, mod, _, name = k.split("/")
        path = os.path.join(ROOT, "9_16_train_set", "train", mod, "label", name.replace(".jpg", ".json"))
        d = json.load(open(path, encoding="utf-8"))
        gt[k] = [{"label": s["label"], "poly": poly(s["points"]), "reason": s.get("reason")}
                 for s in d["shapes"] if len(s["points"]) >= 3]
    return gt


def match(preds, gts, label):
    """回傳 (tp, fp, fn, 配對清單[(pred, gt)])"""
    P = sorted([p for p in preds if p["label"] == label], key=lambda p: -p.get("conf", 1))
    G = [g for g in gts if g["label"] == label]
    used, pairs = set(), []
    for p in P:
        pp = poly(p["points"])
        best, bj = IOU_THR, -1
        for j, g in enumerate(G):
            if j in used:
                continue
            v = iou(pp, g["poly"])
            if v >= best:
                best, bj = v, j
        if bj >= 0:
            used.add(bj)
            pairs.append((p, G[bj]))
    tp = len(pairs)
    return tp, len(P) - tp, len(G) - tp, pairs


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def score(raw, gt, thr, reasons=None):
    res = {}
    text = []
    for label in ("solar_panel", "crack", "hotspot"):
        TP = FP = FN = 0
        for k, preds in raw.items():
            ps = [p for p in preds if p["conf"] >= thr.get(label, 0.25)]
            tp, fp, fn, pairs = match(ps, gt[k], label)
            TP, FP, FN = TP + tp, FP + fp, FN + fn
            if reasons and label != "solar_panel":
                text += [bigram_f1(reasons[label], g["reason"] or "") for _, g in pairs]
                text += [0.0] * (fp + fn)
        res[label] = (f1(TP, FP, FN), TP, FP, FN)
    loc = sum(v[0] for v in res.values()) / len(res)
    txt = sum(text) / len(text) if text else None
    return loc, txt, res


def main():
    raw = json.load(open(os.path.join(HERE, "preds_val.json"), encoding="utf-8"))
    gt = load_gt(raw.keys())
    thr = {}
    for label in ("solar_panel", "crack", "hotspot"):
        scores = []
        for t in [x / 100 for x in range(5, 96, 5)]:
            s = score(raw, gt, {**{l: 1.1 for l in ("solar_panel", "crack", "hotspot")}, label: t})[2][label][0]
            scores.append((s, t))
        top = max(s for s, _ in scores)
        # 多個門檻並列最高分時取中間值，避免挑到邊緣、在測試集上不穩
        ties = [t for s, t in scores if s >= top - 1e-9]
        thr[label] = ties[len(ties) // 2]
        print("%-12s best conf %.2f  F1 %.4f  (並列區間 %.2f~%.2f)"
              % (label, thr[label], top, ties[0], ties[-1]))
    reasons = json.load(open(os.path.join(HERE, "reasons.json"), encoding="utf-8"))
    loc, txt, res = score(raw, gt, thr, reasons)
    for l, (f, tp, fp, fn) in res.items():
        print("%-12s F1 %.4f  TP %d FP %d FN %d" % (l, f, tp, fp, fn))
    print("定位(各類 F1 平均) %.4f   文字近似 %.4f   0.7*定位+0.3*文字 ≈ %.4f"
          % (loc, txt, 0.7 * loc + 0.3 * txt))
    print("（文字分數用 bigram 近似，官方用 BERTScore，通常會比這裡高）")
    json.dump(thr, open(os.path.join(HERE, "thresholds.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
