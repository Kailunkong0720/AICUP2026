# -*- coding: utf-8 -*-
"""文字分數試探：灰階「二極體型」hotspot 改用二極體類原句（10/24）。

F1_TEXT 0.99228 → raw 0.6969（≥ 0.70 即滿分，總分 +0.0023）。raw 是各成因類別平均 s 的調和平均，最低的類別拖累最多。
我們幾乎所有 hotspot 用同一句隱裂原句（隱裂類拿滿分），二極體類（訓練集 38 筆：G03 31、G04 7）可能只有約 0.58。
diode_feat.py：「面板 1/3 寬整條發熱」特徵在訓練集 AUC 0.909、前 20 名全是二極體類。測試集灰階高分的 hotspot
目視是整條帶狀發熱（彩色高分的多為亮度漸層 → 不動）。
只改：灰階 hotspot、目前用 hotspot_eo_ok 句、diode 分數 ≥ thr → 換成 G03 最常見的二極體原句。其他（定位、彩色、crack）全部不動。
用法：python text_diode.py base=<提交檔> thr=1.5 out=<名稱>
"""
import json, glob, os, sys, csv
from collections import Counter
import numpy as np
from p790_quota import match

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def g03_diode_sentence():
    groups = {r["id"] if "id" in r else list(r.values())[0]: list(r.values())[1]
              for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    c = Counter()
    for f in glob.glob(os.path.join(ROOT, "9_16_train_set", "train", "IR", "label", "*.json")):
        i = os.path.splitext(os.path.basename(f))[0]
        for s in json.load(open(f, encoding="utf-8"))["shapes"]:
            r = (s.get("reason") or "").strip()
            if s["label"] == "hotspot" and ("二極體" in r) and groups.get(i) == "G03":
                c[r] += 1
    return c.most_common(5)


def main(base, thr, out):
    R = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    top = g03_diode_sentence()
    print("G03 二極體原句（前 5）：", top)
    sent = top[0][0]
    side = {(k, j): s for k, j, s in json.load(open(os.path.join(HERE, "side_diode.json"), encoding="utf-8"))["values"]}
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    X = json.load(open(base, encoding="utf-8"))
    changed = []
    for k, v in d.items():
        if "/IR/" not in k or any(o.get("color") for o in v):
            continue
        hix = [i for i, o in enumerate(X.get(k, [])) if o["label"] == "hotspot"]
        if not hix:
            continue
        js = [j for j, o in enumerate(v) if "hot" in o]
        mp = match([X[k][i] for i in hix], [v[j]["points"] for j in js])
        for a, b in mp.items():
            o = X[k][hix[a]]
            if side[(k, js[b])] >= thr and o.get("reason") == R["hotspot_eo_ok"]:
                o["reason"] = sent
                changed.append((k.split("/")[-1], js[b], round(side[(k, js[b])], 2)))
    json.dump(X, open(os.path.join(ROOT, "submission_%s.json" % out), "w", encoding="utf-8"), ensure_ascii=False,
              allow_nan=False, separators=(",", ":"))
    print("換句 %d 片（灰階、原本隱裂句、diode ≥ %.2f）：%s" % (len(changed), thr, changed))
    print("→ submission_%s.json；句子：%s" % (out, sent))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], float(o.get("thr", 1.5)), o["out"])
