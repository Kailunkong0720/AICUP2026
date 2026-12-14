# -*- coding: utf-8 -*-
"""畫 YOLO 的訓練 / 驗證 loss 曲線，檢查 overfitting / underfitting。
只有官方分組 fold 0 的模型（*_of0*）驗證集是沒看過的場景，曲線才有參考價值。
用法：python tools/plot_curves.py <輸出圖> run1 run2 ...
"""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out, runs = sys.argv[1], sys.argv[2:]
fig, axes = plt.subplots(len(runs), 3, figsize=(15, 3.6 * len(runs)), squeeze=False)
for row, run in zip(axes, runs):
    rows = list(csv.DictReader(open(os.path.join(HERE, "runs", run, "results.csv"))))
    g = lambda k: [float(r[k]) for r in rows]
    ep = g("epoch")
    for ax, (tr, va, title) in zip(row[:2], (("train/seg_loss", "val/seg_loss", "seg loss"),
                                             ("train/cls_loss", "val/cls_loss", "cls loss"))):
        ax.plot(ep, g(tr), label="train"); ax.plot(ep, g(va), label="val")
        ax.set_title("%s  %s" % (run, title)); ax.legend(); ax.set_xlabel("epoch")
    row[2].plot(ep, g("metrics/mAP50(M)"), label="mask mAP50")
    row[2].plot(ep, g("metrics/mAP50-95(M)"), label="mask mAP50-95")
    row[2].set_title("%s  val metrics" % run); row[2].legend(); row[2].set_xlabel("epoch")
    best = max(range(len(rows)), key=lambda i: g("metrics/mAP50-95(M)")[i])
    print("%s：最佳 epoch %d / %d，val seg loss 最低在 epoch %d"
          % (run, ep[best], len(ep), ep[min(range(len(rows)), key=lambda i: g("val/seg_loss")[i])]))
plt.tight_layout()
plt.savefig(out, dpi=80)
