# -*- coding: utf-8 -*-
"""「hotspot 應該是熱的」物理檢查：每片彩色面板（轉灰階後）算
  hot  = 99.5 百分位 - 中位數（面板內最亮處比一般高多少）
  cold = 中位數 - 0.5 百分位（最暗處比一般低多少）
兩版都選的 hotspot 有 71% 熱斑主導；big8 新加的只有 28%（多半是暗的異常，例如接線盒、陰影）。
用法：
  python hot_physics.py cache                  算所有彩色面板的 hot / cold，寫回 preds_test_tta.json（ph_hot、ph_cold）
  python hot_physics.py judges f1,f2,...       每個判斷者前 900 名：熱斑主導比例、hot 中位數
  python hot_physics.py subs a.json b.json ... 提交檔（彩色 IR 的 hotspot）的同樣統計
"""
import json, os, sys
import numpy as np
import hotspot_cls as H
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
N = 900


def panel_stats(gray, pts):
    g = H.warp_panel(gray, np.asarray(pts)).astype(np.float32)[4:-4, 4:-4]
    m = np.median(g)
    return float(np.percentile(g, 99.5) - m), float(m - np.percentile(g, 0.5))


def cache():
    path = os.path.join(HERE, "preds_test_tta.json")
    d = json.load(open(path, encoding="utf-8"))
    for k, v in d.items():
        if not v or not v[0].get("color"):
            continue
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        for o in v:
            if o.get("color"):
                o["ph_hot"], o["ph_cold"] = [round(x, 2) for x in panel_stats(gray, o["points"])]
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote ph_hot / ph_cold")


def summary(name, objs):
    h = np.array([o["ph_hot"] for o in objs]); c = np.array([o["ph_cold"] for o in objs])
    print("%-24s n=%4d  熱斑主導 %3.0f%%  hot 中位數 %5.1f  cold 中位數 %5.1f" % (name, len(objs), 100 * (h > c).mean(),
          np.median(h), np.median(c)), flush=True)


def judges(fields):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    items = [o for v in d.values() for o in v if o.get("color")]
    summary("全部彩色面板", items)
    for f in fields:
        s = pct_rank(np.array([o[f] for o in items]))
        summary(f, [items[i] for i in np.argsort(-s)[:N]])


def subs(files):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    look = {(k, tuple(map(tuple, np.round(np.array(o["points"]), 0).astype(int).tolist()))): o
            for k, v in d.items() for o in v if o.get("color")}
    for f in files:
        sel = json.load(open(os.path.join(HERE, "preds_test_sel%s.json" % f), encoding="utf-8")) if not f.endswith(".json") \
            else None
        if sel is None:
            continue
        objs = [o for v in sel.values() for o in v if o.get("color") and o.get("hot") == 1.0]
        for o in objs:
            if "ph_hot" not in o:
                o.update({kk: look.get(kk, {}) for kk in ()})
        summary(f, objs)


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        cache()
    elif sys.argv[1] == "judges":
        judges(sys.argv[2].split(","))
