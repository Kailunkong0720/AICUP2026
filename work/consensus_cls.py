# -*- coding: utf-8 -*-
"""四方共識 pseudo-label -> 彩色專用的 ConvNeXt 分類器（self-training / 知識蒸餾）。

彩色測試面板沒有標註。用四個判斷者（ConvNeXt、Qwen 4B、Qwen 8B、InternVL）的百分位排名：
  正樣本：四個都排在前 POS_PCT（都認為是 hotspot）
  負樣本：四個都排在後 NEG_PCT（都認為不是），隨機抽最多 NEG_RATIO × 正樣本數
單一 VLM 當老師的版本（color_cls.py）可靠度不夠；四方都同意的標註錯誤率低很多。
訓練 = 灰階訓練面板（真標註）+ 彩色共識樣本，骨幹和 all_cnx 相同（ConvNeXt-Tiny、lr 1e-3、12 epoch）。
用法：python consensus_cls.py   -> runs/hotspot_cls_all_cons.pt，並在 preds_test_tta.json 加上 hot_cons
"""
import json, os
import numpy as np
import torch
from mix_scores import pct_rank
from hotspot_cls import load_dataset, fit, predict
from color_cls import color_crops

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("hot_cnx", "vlm_avg", "vlm8_avg", "vlmI_avg3")
POS_PCT, NEG_PCT, NEG_RATIO = 0.97, 0.5, 8


def main(fields=FIELDS, name="all_cons", field_out="hot_cons", mode="all", arch="convnext_tiny", seed=0):
    """mode=all：所有判斷者都排在前 POS_PCT 才當正樣本（判斷者多時太嚴）；
    mode=mean：平均排名前 3% 且每個判斷者都 >= 0.85 當正樣本，平均排名後 50% 當負樣本。"""
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    items = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    R = np.stack([pct_rank(np.array([d[k][j][f] for k, j in items])) for f in fields])
    if mode == "mean":
        m = R.mean(0)
        pos = np.where((m >= np.quantile(m, POS_PCT)) & (R.min(0) >= 0.85))[0]
        neg = np.where(m < np.quantile(m, NEG_PCT))[0]
    else:
        pos = np.where((R >= POS_PCT).all(0))[0]
        neg = np.where((R < NEG_PCT).all(0))[0]
    neg = np.random.RandomState(0).choice(neg, min(len(neg), NEG_RATIO * len(pos)), replace=False)
    print("共識正樣本 %d、負樣本 %d（彩色面板 %d）" % (len(pos), len(neg), len(items)), flush=True)
    sel = [items[i] for i in pos] + [items[i] for i in neg]
    crops = color_crops(d, sel)
    Xc = np.stack([crops[t] for t in sel])
    yc = np.array([1] * len(pos) + [0] * len(neg))
    X, y, _ = load_dataset()
    Xa, ya = np.concatenate([X, Xc]), np.concatenate([y, yc])
    # lr 1e-3 時沒有收斂（loss 停在 1.64），改用 3e-4
    model = fit(Xa, ya, np.ones(len(ya), bool), arch=arch, lr=3e-4, seed=seed)
    torch.save(model.state_dict(), os.path.join(HERE, "runs", "hotspot_cls_%s.pt" % name))
    open(os.path.join(HERE, "runs", "hotspot_cls_%s.arch" % name), "w").write("%s 64 96" % arch)
    allc = color_crops(d, items)
    p = predict(model, np.stack([allc[t] for t in items]))
    # 重新讀檔再寫入，避免覆蓋訓練期間其他程式加的欄位
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    for (k, j), v in zip(items, p):
        d[k][j][field_out] = round(float(v), 5)
    json.dump(d, open(os.path.join(HERE, "preds_test_tta.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote", field_out)


if __name__ == "__main__":
    # python consensus_cls.py [fields=a,b,c] [name=all_cons] [field=hot_cons] [mode=all|mean]
    import sys
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    main(tuple(opts["fields"].split(",")) if "fields" in opts else FIELDS, opts.get("name", "all_cons"),
         opts.get("field", "hot_cons"), opts.get("mode", "all"), opts.get("arch", "convnext_tiny"),
         int(opts.get("seed", 0)))
