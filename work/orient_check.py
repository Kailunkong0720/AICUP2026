# -*- coding: utf-8 -*-
"""切圖方向檢查（10/28）：hotspot_cls.warp_panel 把 minAreaRect 長邊轉成垂直；被影像邊緣截掉的面板可見部分可能變成
「寬 > 高」，長邊方向和同圖其他面板差 90°，切圖就被轉錯（strip_feat.py 已用同圖面板中位方向修正）。
統計：訓練集 GT 面板（hotspot / 一般）、測試灰階近拍 / 密集 / 彩色，有多少面板方向和同圖中位方向差 > 45°。
用法：python orient_check.py
"""
import json, os, glob
import numpy as np
import cv2
import strip_feat as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def long_angle(p):
    box = cv2.boxPoints(cv2.minAreaRect(np.array(p, np.float32)))
    e = [box[1] - box[0], box[2] - box[1]]
    n = [np.linalg.norm(x) for x in e]
    return F._ang(e[int(np.argmax(n))]), max(n) / max(min(n), 1e-6)


def flipped(polys):
    ax = F.axis_of(polys)
    out = []
    for p in polys:
        a, r = long_angle(p)
        d = min(abs(a - ax), 180 - abs(a - ax)) if ax is not None else 0
        out.append(d > 45)
    return out


def main():
    c = {"train_hot": [0, 0], "train_panel": [0, 0]}
    for f in glob.glob(os.path.join(ROOT, "9_16_train_set", "train", "IR", "label", "*.json")):
        sh = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        for s, fl in zip(sh, flipped([s["points"] for s in sh])):
            key = "train_hot" if s["label"] == "hotspot" else "train_panel"
            c[key][0] += fl; c[key][1] += 1
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_strip.json"), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    for k, v in S.items():
        if "/IR/" not in k:
            continue
        pan = [o for o in v if o["label"] in ("solar_panel", "hotspot")]
        grp = "color" if any(o.get("color") for o in d.get(k, [])) else ("dense" if len(pan) >= 60 else "close")
        for o, fl in zip(pan, flipped([o["points"] for o in pan])):
            for key in ("test_%s_all" % grp, "test_%s_hot" % grp) if o["label"] == "hotspot" else ("test_%s_all" % grp,):
                c.setdefault(key, [0, 0]); c[key][0] += fl; c[key][1] += 1
    for k, (a, n) in sorted(c.items()):
        print("%-18s 方向轉錯 %5d / %6d（%.1f%%）" % (k, a, n, 100 * a / max(n, 1)))


if __name__ == "__main__":
    main()
