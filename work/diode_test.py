# -*- coding: utf-8 -*-
"""測試集 hotspot 的二極體型分數（diode_feat.feats），找出外觀非常像旁路二極體導通的 hotspot（10/24）。
門檻 = 訓練集 hotspot diode 分數第 20 名（前 20 名全部是二極體類）。
用法：python diode_test.py [sel=pdgs25]   → side_diode.json（所有 IR 面板的 diode 分數）並印出選中 hotspot 的統計
"""
import json, glob, os, sys
import numpy as np
import hotspot_cls as H
from diode_feat import feats
from official_metric import root_cause_category

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def train_threshold(top=20):
    X, y, ids = H.load_dataset()
    s = np.array([feats(X[i])[2] for i in np.where(y == 1)[0]])
    return float(np.sort(s)[::-1][top - 1])


def main(sel_name):
    H.set_crop(64, 96); H.set_margin(0)
    thr = train_threshold()
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    sel = json.load(open(os.path.join(HERE, "preds_test_sel%s.json" % sel_name), encoding="utf-8"))
    vals, rows = [], []
    for k, v in d.items():
        if "/IR/" not in k or not any("hot" in o for o in v):
            continue
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [o["points"] for o in v if "hot" in o])
        for j, o in enumerate(v):
            if "hot" not in o:
                continue
            sc = feats(H.make_input(gray, o["points"], med, std))[2]
            vals.append([k, j, round(float(sc), 4)])
            if sel[k][j].get("hot") == 1.0:
                rows.append((k, j, sc, bool(o.get("color"))))
    json.dump({"field": "diode", "values": vals}, open(os.path.join(HERE, "side_diode.json"), "w", encoding="utf-8"))
    print("訓練集門檻（前 20 名全是二極體）：%.3f" % thr)
    for name, flt in (("灰階", lambda r: not r[3]), ("彩色", lambda r: r[3])):
        s = np.array([r[2] for r in rows if flt(r)])
        print("%s hotspot %d 片：diode ≥ 門檻 %d 片；分數 90 / 99 百分位 %.2f / %.2f" % (name, len(s), (s >= thr).sum(), *np.percentile(s, [90, 99])))
    hi = sorted([r for r in rows if r[2] >= thr], key=lambda r: -r[2])
    print("超過門檻：", [(r[0].split("/")[-1], r[1], round(r[2], 2), "彩色" if r[3] else "灰階") for r in hi])


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main("TC_" + o.get("sel", "pdgs25"))
