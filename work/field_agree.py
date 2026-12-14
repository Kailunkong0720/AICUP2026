# -*- coding: utf-8 -*-
"""彩色測試面板上，任意分數欄位兩兩之間「前 N 名重疊數」與 Spearman 相關（新 VLM 上線前的健全檢查）。
重疊 < 450 通常代表該判斷者失效（color_agree.py 的經驗）。
用法：python field_agree.py hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,glm [n=1100] [src=preds_test_tta.json]
"""
import json, os, sys
import numpy as np
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))


def main(fields, n, src):
    d = json.load(open(os.path.join(HERE, src), encoding="utf-8"))
    items = [o for v in d.values() for o in v if o.get("color")]
    fields = [f for f in fields if all(f in o for o in items)]
    R = {f: pct_rank(np.array([o[f] for o in items])) for f in fields}
    top = {f: set(np.argsort(-R[f])[:n]) for f in fields}
    print("彩色面板 %d 片，前 %d 名重疊數（右上）/ Spearman（左下）" % (len(items), n))
    print("%-10s" % "" + "".join("%10s" % f[:9] for f in fields))
    for i, a in enumerate(fields):
        row = []
        for j, b in enumerate(fields):
            if i == j:
                row.append("%10s" % "-")
            elif j > i:
                row.append("%10d" % len(top[a] & top[b]))
            else:
                row.append("%10.3f" % np.corrcoef(R[a], R[b])[0, 1])
        print("%-10s" % a[:9] + "".join(row))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1].split(","), int(opts.get("n", 1100)), opts.get("src", "preds_test_tta.json"))
