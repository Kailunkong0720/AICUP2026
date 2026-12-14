# -*- coding: utf-8 -*-
"""彩色 IR 的 hotspot：多個判斷者的百分位排名平均後取前 N 片（灰階維持分類器 hot）。

排行榜結果（10/17）：彩色 IR 上 VLM（L：hotspot 0.397）比分類器（H：0.296）準，
兩者平均（O：0.416）更好。這裡可以再加入局部熱斑分數 spot 等其他判斷者。
做法：彩色面板的 hot 改成 1.0（前 N 名）或 0.0，原分類器分數另存在 hot_cls；
輸出可直接給 hybrid_ir.py（hot_color=0.5）或 build_submission.py（hotspot_color=0.5）。
用法：python select_color.py <含各分數欄位的檔> <輸出檔> fields=hot,vlm,spot [n=821] [w=1,1,1]
"""
import json, os, sys
import numpy as np
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))


def tie_rank(x):
    """同分取平均名次的百分位排名（偵測器分數大多是 0：pct_rank 會把同分排出任意先後 = 加雜訊）。"""
    from scipy.stats import rankdata
    return (rankdata(x, method="average") - 1) / max(len(x) - 1, 1)


def main(src, out, fields, n, w):
    d = json.load(open(os.path.join(HERE, src), encoding="utf-8"))
    items = [o for v in d.values() for o in v if o.get("color")]
    # 欄位名稱結尾加 "~"（例如 det_ext~）→ 同分取平均名次；其他欄位維持原本的 pct_rank（結果和以前完全相同）
    ranks = np.array([tie_rank(np.array([o[f[:-1]] for o in items])) if f.endswith("~")
                      else pct_rank(np.array([o[f] for o in items])) for f in fields])
    w = np.asarray(w, float) / np.sum(w)
    mix = (ranks * w[:, None]).sum(0)
    top = set(np.argsort(-mix)[:n])
    for i, o in enumerate(items):
        o["hot_cls"] = o["hot"]
        o["mix"] = round(float(mix[i]), 5)
        o["hot"] = 1.0 if i in top else 0.0
    json.dump(d, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote %s：彩色 hotspot 取前 %d 片（%s，權重 %s）" % (out, n, ",".join(fields), list(np.round(w, 2))))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    fields = opts["fields"].split(",")
    w = [float(x) for x in opts["w"].split(",")] if "w" in opts else [1.0] * len(fields)
    main(sys.argv[1], sys.argv[2], fields, int(opts.get("n", 821)), w)
