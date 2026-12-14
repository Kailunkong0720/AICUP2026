# -*- coding: utf-8 -*-
"""修正 topk 範圍外面板的填值：舊版 vlm_hotspot.py 一律填 0，但 Gemma 存的是 Yes−No logit 差（可以是負的），
填 0 會讓 1 萬多片沒評的面板排在「模型說 No」的面板前面。這裡重算同一份 topk 名單，範圍外改填 val。
用法：python fix_fill.py g4_f [topk=3000] [val=-100]
"""
import json, os, sys, time
from vlm_hotspot import topk_filter

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    field = sys.argv[1]
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    k, val = int(opts.get("topk", 3000)), float(opts.get("val", -100))
    path = os.path.join(HERE, "preds_test_tta.json")
    d = json.load(open(path, encoding="utf-8"))
    todo = [(a, j) for a, v in d.items() for j, o in enumerate(v) if o.get("color")]
    keep, rest = topk_filter(d, todo, k)
    bad = sum(d[a][j][field] != 0.0 for a, j in rest)
    assert bad == 0, "範圍外有 %d 片不是 0 → topk 名單對不上，不修改" % bad
    for a, j in rest:
        d[a][j][field] = val
    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    for _ in range(30):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            time.sleep(2)
    neg = sum(d[a][j][field] < 0 for a, j in keep)
    print("%s：範圍外 %d 片改成 %g；範圍內 %d 片（其中 %d 片 < 0）" % (field, len(rest), val, len(keep), neg))
