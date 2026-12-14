# -*- coding: utf-8 -*-
"""評估 IR 完整流程（分割找面板 + hotspot 分類器）在 GroupKFold 驗證集上的表現。

用法：python eval_fold.py <reclassify 後的預測檔> [<預測檔2> ...]
對每個檔印出：solar_panel F1、hotspot F1（掃 hot 門檻），以及兩者在不同 IoU 門檻下的 F1。
定位評分用 IoU 一對一配對的 F1 近似官方 TIoU。
"""
import json, os, sys
import evaluate as E

PANEL_CONF = 0.65


def apply(raw, hot_thr):
    out = {}
    for k, objs in raw.items():
        res = []
        for o in objs:
            if o["hot"] >= hot_thr:
                res.append(dict(o, label="hotspot", conf=o["hot"]))
            elif o["conf"] >= PANEL_CONF:
                res.append(dict(o, label="solar_panel"))
        out[k] = res
    return out


def f1_for(preds, gt, label, iou):
    E.IOU_THR = iou
    TP = FP = FN = 0
    for k, ps in preds.items():
        tp, fp, fn, _ = E.match(ps, gt[k], label)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
    return E.f1(TP, FP, FN), TP, FP, FN


def main(paths):
    for path in paths:
        raw = {k: v for k, v in json.load(open(path, encoding="utf-8")).items() if "/IR/" in k}
        gt = E.load_gt(raw.keys())
        print("==", os.path.basename(path))
        best = None
        for t in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
            p = apply(raw, t)
            f, tp, fp, fn = f1_for(p, gt, "hotspot", 0.5)
            print("  hot>=%.2f  hotspot F1 %.3f (TP %d FP %d FN %d)" % (t, f, tp, fp, fn))
            if best is None or f > best[0]:
                best = (f, t)
        p = apply(raw, best[1])
        for iou in (0.5, 0.75):
            fp_ = f1_for(p, gt, "solar_panel", iou)
            fh = f1_for(p, gt, "hotspot", iou)
            print("  IoU>=%.2f  solar_panel F1 %.3f | hotspot F1 %.3f  (hot>=%.2f)" % (iou, fp_[0], fh[0], best[1]))


if __name__ == "__main__":
    main(sys.argv[1:])
