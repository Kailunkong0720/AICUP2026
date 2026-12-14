# -*- coding: utf-8 -*-
"""整理分類器訓練曲線，判斷過擬合 / 欠擬合（讀 train_cls_of*_<tag>_s*.log 的每輪 loss、val AUC、val F1）。

判斷方式（每個設定 × 3 場景 × 2 seed 平均）：
  最佳輪：val F1 最高的那一輪；最後輪 F1 比最佳低很多 → 過擬合（後段背下訓練場景）
  最佳輪 = 最後一輪且 F1 還在上升 → 欠擬合（還沒學夠，可以多訓練幾輪）
用法：python fit_curves.py sw_lr1 sw_aug sw_cslr1 ...
"""
import glob, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAT = re.compile(r"epoch (\d+) loss ([\d.]+)\s+val AUC ([\d.na]+)\s+best F1 ([\d.]+)")


def parse(path):
    """PowerShell 的 *> 轉向會寫成 UTF-16，先判斷編碼。"""
    raw = open(path, "rb").read()
    text = raw.decode("utf-16", errors="ignore") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or raw[1:2] == b"\x00" \
        else raw.decode("utf-8", errors="ignore")
    rows = []
    for line in text.splitlines():
        m = PAT.search(line)
        if m and m.group(3) != "nan":
            rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    return rows


def summarize(tag):
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, "train_cls_of[012]_%s_s[0-9].log" % tag))):
        r = parse(f)
        if not r:
            continue
        f1 = np.array([x[3] for x in r])
        auc = np.array([x[2] for x in r])
        best = int(f1.argmax())
        out.append(dict(name=os.path.basename(f)[10:-4], epochs=len(r), best_ep=r[best][0], best_f1=f1[best],
                        last_f1=f1[-1], last_loss=r[-1][1], rising=len(f1) >= 3 and f1[-1] >= f1[-3:].max() - 1e-9,
                        best_auc=auc.max(), best_auc_ep=int(auc.argmax()) + 1, last_auc=auc[-1]))
    if not out:
        return None
    # 用 AUC（不受門檻影響）判斷排序能力有沒有變差；固定門檻 F1 掉很多但 AUC 不掉 = 只是機率變得過度自信
    adrop = np.mean([o["best_auc"] - o["last_auc"] for o in out])
    late = np.mean([o["best_auc_ep"] >= o["epochs"] - 1 for o in out])
    drop = np.mean([o["best_f1"] - o["last_f1"] for o in out])
    if adrop > 0.02:
        verdict = "排序過擬合（AUC 最後比最佳低 %.3f）" % adrop
    elif late >= 0.5:
        verdict = "可能欠擬合（%.0f%% 的模型 AUC 最佳在最後 2 輪）" % (100 * late)
    else:
        verdict = "排序大致剛好（AUC 只低 %.3f）" % adrop
    if drop > 0.15:
        verdict += "；固定門檻 F1 掉 %.2f → 機率過度自信" % drop
    return out, drop, late, verdict


if __name__ == "__main__":
    print("%-10s %4s %8s %8s %8s %8s %8s  %s" % ("設定", "模型", "最佳AUC", "最後AUC", "AUC最佳輪", "最佳F1", "最後F1", "判斷"))
    for tag in sys.argv[1:]:
        s = summarize(tag)
        if not s:
            print("%-10s （沒有紀錄）" % tag)
            continue
        out, drop, late, verdict = s
        m = lambda k: np.mean([o[k] for o in out])
        print("%-10s %4d %8.4f %8.4f %8.1f %8.3f %8.3f  %s" % (tag, len(out), m("best_auc"), m("last_auc"),
              m("best_auc_ep"), m("best_f1"), m("last_f1"), verdict))
