# -*- coding: utf-8 -*-
"""在官方分組的驗證折上，公平比較不同的 hotspot 判斷方式（送出相同數量的 hotspot）。

判斷方式：hot（原分類器）、vlm（VLM）、spot（局部熱斑分數）等檔案裡有的分數欄位，
以及 mix（hot + vlm 百分位排名平均）、mix_all（全部欄位平均）。
每種方式都取分數最高的前 N 片面板當 hotspot（N 掃好幾個值），其餘 conf >= 0.65 的當 solar_panel，
再用官方評分（official_metric.py）計分。
用法：python val_mix.py <驗證預測檔> [fold=0] [n=150,200,250,300,350]
"""
import json, os, sys
import numpy as np
import official_metric as M
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))
PANEL_CONF = 0.65


def select(d, field, n):
    items = [(k, j) for k, v in d.items() for j, o in enumerate(v)]
    s = np.array([d[k][j][field] for k, j in items])
    top = set(np.argsort(-s)[:n])
    pred = {k: [] for k in d}
    for i, (k, j) in enumerate(items):
        o = d[k][j]
        if i in top:
            pred[k].append({"label": "hotspot", "points": o["points"], "reason": "x"})
        elif o["conf"] >= PANEL_CONF:
            pred[k].append({"label": "solar_panel", "points": o["points"]})
    return pred


def main(path, fold, ns):
    d = {k: v for k, v in json.load(open(os.path.join(HERE, path), encoding="utf-8")).items() if "/IR/" in k}
    items = [o for v in d.values() for o in v]
    fields = [f for f in ("hot", "vlm", "hot_c", "dino", "spot") if all(f in o for o in items)]
    for f in fields:
        r = pct_rank(np.array([o[f] for o in items]))
        for o, x in zip(items, r):
            o[f + "_r"] = x
    if "vlm" in fields:
        for o in items:
            o["mix"] = (o["hot_r"] + o["vlm_r"]) / 2
        fields.append("mix")
    if len(fields) > 3:
        base = [f for f in fields if f != "mix"]
        for o in items:
            o["mix_all"] = float(np.mean([o[f + "_r"] for f in base]))
        fields.append("mix_all")
    ids = json.load(open(os.path.join(HERE, "folds.json")))[fold]
    gt = M.load_train_gt(ids, ("IR",))
    n_gt = sum(o["label"] == "hotspot" for v in gt.values() for o in v)
    print("fold %s：IR 面板 %d 片，GT hotspot %d 個" % (fold, len(items), n_gt))
    print("%-8s" % "N" + "".join("%10s" % f for f in fields))
    for n in ns:
        row = []
        for f in fields:
            _, per = M.f1_tiou(select(d, f, n), gt)
            row.append(per.get("hotspot", 0))
        print("%-8d" % n + "".join("%10.4f" % v for v in row), flush=True)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], opts.get("fold", "0"), [int(x) for x in opts.get("n", "150,200,250,300,350").split(",")])
