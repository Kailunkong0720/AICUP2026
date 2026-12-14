# -*- coding: utf-8 -*-
"""測試時重新拉色階（ext_det_test.py remap=lo,hi）的效果檢查：沒有彩色標準答案，只能看代理指標——
偵測器前 900 名的亮點主導比例（上傳前檢查的依據）、和 Qwen3.8 / hot_ccq 前 1100 名的重疊、觸發比例。
用法：python ext_remap_sweep.py run=ext_hot_m [w=best] [tiles=2] [settings=none;40,180;60,160;20,150]
"""
import json, os, sys
import numpy as np
import ext_det_test as T

HERE = os.path.dirname(os.path.abspath(__file__))


def stats(field):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    side = json.load(open(os.path.join(HERE, "side_%s.json" % field), encoding="utf-8"))
    val = {(k, j): s for k, j, s in side["values"]}
    items = [((k, j), o) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    s = np.array([val[key] for key, _ in items])
    h = np.array([o["ph_hot"] for _, o in items]); c = np.array([o["ph_cold"] for _, o in items])
    top9 = np.argsort(-s)[:900]
    top11 = set(np.argsort(-s)[:1100].tolist())
    ov = {}
    for f in ("q38_avg3", "hot_ccq", "vlmI_avg3"):
        x = np.array([o[f] for _, o in items])
        ov[f] = len(top11 & set(np.argsort(-x)[:1100].tolist()))
    return "觸發>0.25 %4.1f%%  前900亮點主導 %2.0f%%  前1100重疊 q38 %d / ccq %d / ivl %d" % (
        100 * (s > 0.25).mean(), 100 * (h[top9] > c[top9]).mean(), ov["q38_avg3"], ov["hot_ccq"], ov["vlmI_avg3"])


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    run, w, tiles = o["run"], o.get("w", "best"), int(o.get("tiles", 2))
    for st in o.get("settings", "none;40,180;60,160;20,150").split(";"):
        lohi = None if st == "none" else tuple(float(x) for x in st.split(","))
        field = "det_sw_%s_%s" % (run, st.replace(",", "_"))
        T.main(run, field, 640, tiles, (0,), lohi, w)
        print("%-12s %-8s %s" % (run + ":" + w, st, stats(field)), flush=True)
