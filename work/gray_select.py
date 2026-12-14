# -*- coding: utf-8 -*-
"""灰階 IR 的 hotspot 改用 ensemble 挑選（數量維持不變，避免根因文字的成因類別消失）。

目前灰階 hotspot = ResNet18 分數 >= 0.8（102 個）；D 實驗顯示它們大多是誤報，
但 g36 實驗顯示完全拿掉部分灰階 hotspot 會讓文字變 0。這裡改成：
  灰階面板的分數 = ConvNeXt（hot_cnx）0.5 + 三個 VLM（gvlm / gvlm8 / gvlmI）各 1/6 的百分位排名平均，
  取前 N 個（預設 = 原本的數量）當 hotspot。
做法和 select_color.py 相同：灰階面板的 hot 改成 1.0 / 0.0，原分類器分數另存 hot_cls_gray。
用法：python gray_select.py <輸入檔（彩色已選好）> <輸出檔> [n=102] [w=3,1,1,1] [keep_eo=1]
"""
import json, os, sys
import numpy as np
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("hot_cnx", "gvlm", "gvlm8", "gvlmI")


def main(src, out, n, w, keep_eo=False, fields=FIELDS):
    """keep_eo：同編號 EO 圖有 crack 的灰階 hotspot 維持原判斷（訓練集 83% 同時有 hotspot，
    也是「破裂型」成因類別的來源），只替換其餘的。"""
    d = json.load(open(os.path.join(HERE, src), encoding="utf-8"))
    eo_crack = {k.replace("/EO/", "/IR/") for k, v in d.items() if "/EO/" in k
                and any(o["label"] == "crack" and o["conf"] >= 0.5 for o in v)}
    pairs = [(k, o) for k, v in d.items() if "/IR/" in k for o in v if "hot" in o and not o.get("color")]
    items = [o for _, o in pairs]
    before = sum(o["hot"] >= 0.8 for o in items)
    n = n or before
    w = np.asarray(w, float) / np.sum(w)
    mix = sum(wi * pct_rank(np.array([o[f] for o in items])) for wi, f in zip(w, fields))
    old = {i for i, o in enumerate(items) if o["hot"] >= 0.8}
    if keep_eo:
        fixed = {i for i in old if pairs[i][0] in eo_crack}
        pool = [i for i in np.argsort(-mix) if pairs[i][0] not in eo_crack]
        top = fixed | set(pool[:max(0, n - len(fixed))])
        print("保留 EO 有 crack 的灰階 hotspot %d 個，其餘 %d 個由 ensemble 選" % (len(fixed), n - len(fixed)))
    else:
        top = set(np.argsort(-mix)[:n])
    for i, o in enumerate(items):
        o["hot_cls_gray"] = o["hot"]
        o["hot"] = 1.0 if i in top else 0.0
    json.dump(d, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("灰階 hotspot：原本 %d 個 → ensemble 選 %d 個（和原本重疊 %d）" % (before, n, len(top & old)))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    # fields=hot_big8 w=1：只用新分類器重選（10/19 起）
    main(sys.argv[1], sys.argv[2], int(opts["n"]) if "n" in opts else None,
         [float(x) for x in opts.get("w", "3,1,1,1").split(",")], opts.get("keep_eo") == "1",
         tuple(opts["fields"].split(",")) if "fields" in opts else FIELDS)
