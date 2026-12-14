# -*- coding: utf-8 -*-
"""彩色 hotspot 候選的快速篩選（不產生提交檔）：在記憶體裡照 select_color.py 的方式選前 n 片，
和主版本（preds_test_selTC_consq_best.json）比較換進 / 換出，並對照排行榜反推的面板：
  已知假 = 偵測器兩次掉分上傳換進的面板（約 9 成是假的）；已知真 = 被換出的面板（約一半是真的）
好的候選：換進的面板幾乎不在「已知假」裡。
另外印出每個欄位對「已知真 vs 已知假」的 AUC（注意：兩群由偵測器偏好決定，只當參考）。
用法（模組）：from screen import screen; screen({"hot_ccq":1.5, ..., "新欄位~":1.0})
      （命令列）python screen.py field=vlm_p4 w=0.5,1.0,1.5
"""
import json, os, sys
import numpy as np
from mix_scores import pct_rank
from select_color import tie_rank
from hotspot_cls import auc

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = {"hot_ccq": 1.5, "an_knn": 1.5, "vlm_avg": 0.5, "vlm8_avg": 0.5, "vlmI_avg3": 0.5, "q38_avg3": 1.5}
_C = {}


def _load():
    if not _C:
        d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
        keys = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]

        def sel(n):
            s = json.load(open(os.path.join(HERE, "preds_test_sel%s.json" % n), encoding="utf-8"))
            return {(k, j) for k, v in s.items() for j, o in enumerate(v) if o.get("color") and o.get("hot") == 1.0}
        B, A, R = sel("TC_consq_best"), sel("TC_det1_best"), sel("TC_det1r9_w1")
        _C.update(d=d, keys=keys, B=B, lf=(A - B) | (R - B), lt=(B - A) | (B - R))
    return _C


def select(weights, n=900):
    C = _load()
    d, keys = C["d"], C["keys"]
    ranks, ws = [], []
    for f, w in weights.items():
        x = np.array([d[k][j][f.rstrip("~")] for k, j in keys])
        ranks.append(tie_rank(x) if f.endswith("~") else pct_rank(x)); ws.append(w)
    ws = np.array(ws) / np.sum(ws)
    mix = (np.array(ranks) * ws[:, None]).sum(0)
    return {keys[i] for i in np.argsort(-mix)[:n]}


def screen(weights, name=None):
    C = _load()
    S = select(weights)
    i, o = S - C["B"], C["B"] - S
    msg = "%-40s 換 %3d｜換進∩已知假 %3d（%.0f%%）｜換出∩已知真 %3d" % (
        (name or ",".join("%s:%g" % kv for kv in weights.items()))[:40], len(i), len(i & C["lf"]),
        100 * len(i & C["lf"]) / max(len(i), 1), len(o & C["lt"]))
    print(msg, flush=True)
    return len(i), len(i & C["lf"]), len(o & C["lt"])


def field_auc(field):
    C = _load()
    d, keys = C["d"], C["keys"]
    idx = {kj: n for n, kj in enumerate(keys)}
    r = pct_rank(np.array([d[k][j][field] for k, j in keys]))
    it, ifl = [idx[x] for x in C["lt"]], [idx[x] for x in C["lf"]]
    return auc(np.r_[np.ones(len(it)), np.zeros(len(ifl))], np.r_[r[it], r[ifl]])


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    f = o["field"]
    print("%s 對已知真 / 已知假的 AUC：%.3f（vlm_avg 0.651、hot_ccq 0.673、an_knn 0.718）" % (f, field_auc(f.rstrip("~"))))
    screen(BASE, "主版本（應為 0）")
    for w in o.get("w", "0.5,1.0,1.5").split(","):
        screen(dict(BASE, **{f: float(w)}), "+%s w%s" % (f, w))
