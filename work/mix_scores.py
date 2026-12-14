# -*- coding: utf-8 -*-
"""混合兩種 hotspot 判斷：分類器機率（hot）與 VLM 機率（vlm）。

兩者的分數尺度不同，所以先各自轉成百分位排名（0~1），再平均成 mix 欄位。
兩種方法看的東西不同（分類器看面板相對亮度、VLM 看局部熱斑），錯誤不太重疊，平均通常比單一個穩。
用法：python mix_scores.py preds_test_v2_2stage_vlm.json [w_vlm=0.5]
      python mix_scores.py <檔> fields=hot,vlm,hot_c,dino [out=<檔>]   多個判斷者等權平均
輸出：<輸入>_mix.json（彩色 IR 面板多一個 mix 欄位）
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def pct_rank(x):
    order = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return order / max(len(x) - 1, 1)


def main(path, w_vlm=0.5, fields=None, out=None):
    d = json.load(open(os.path.join(HERE, path), encoding="utf-8"))
    items = [o for v in d.values() for o in v if o.get("color")]
    if fields:
        # 多個判斷者等權平均（例如 fields=hot,vlm,hot_c,dino）
        ranks = [pct_rank(np.array([o[f] for o in items])) for f in fields]
        mix = np.mean(ranks, 0)
    else:
        hot = pct_rank(np.array([o["hot"] for o in items]))
        vlm = pct_rank(np.array([o["vlm"] for o in items]))
        mix = (1 - w_vlm) * hot + w_vlm * vlm
    for o, m in zip(items, mix):
        o["mix"] = round(float(m), 5)
    out = out or path.replace(".json", "_mix.json")
    json.dump(d, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote %s（彩色面板 %d 片，%s）" % (out, len(items), "fields=" + ",".join(fields) if fields else "w_vlm=%.2f" % w_vlm))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], float(opts.get("w_vlm", 0.5)),
         opts["fields"].split(",") if "fields" in opts else None, opts.get("out"))
