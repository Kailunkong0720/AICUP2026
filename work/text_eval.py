# -*- coding: utf-8 -*-
"""根因文字（F1_TEXT）在訓練集上的模擬：用 GT hotspot / crack 本身（假設配對都成功），套目前的選句規則，
算每個成因類別的平均 BERTScore（rescaled，官方設定）與 F1_TEXT（調和平均 → (raw-0.3)/0.4）。
排行榜 F1_TEXT 0.99228 → raw ≈ 0.697，只差 0.003 就滿分。比較：
  現行規則：hotspot 依同編號 EO 有沒有 crack 選「破裂」或「隱裂 / 電性」句；crack 依亮度選句（這裡用 GT 類別近似）
  折衷句：從訓練集所有 hotspot 根因句中，找對三個 hotspot 類別都不差的句子（調和平均最高）
用法：python text_eval.py
"""
import json, glob, os, collections
import numpy as np
import official_metric as M

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.path.join(os.path.dirname(HERE), "9_16_train_set", "train")


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(TR, "IR", "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        eo = json.load(open(os.path.join(TR, "EO", "label", i + ".json"), encoding="utf-8"))["shapes"]
        eo_crack = any(s["label"] == "crack" for s in eo)
        for s in json.load(open(f, encoding="utf-8"))["shapes"]:
            if s["label"] == "hotspot":
                rows.append(("hotspot", M.root_cause_category("hotspot", s.get("reason")), eo_crack, s.get("reason")))
        for s in eo:
            if s["label"] == "crack":
                rows.append(("crack", M.root_cause_category("crack", s.get("reason")), None, s.get("reason")))
    return rows


def raw_of(by):
    m = {c: float(np.mean(v)) for c, v in by.items()}
    raw = len(m) / sum(1 / x for x in m.values())
    return raw, min(max((raw - 0.3) / 0.4, 0), 1), m


def main():
    rows = load()
    refs = M.build_refs()
    R = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    crack_sent = {"crack_surface": R["crack_light"], "crack_break": R["crack_dark"]}
    hot_cats = ("hot_break", "hot_microcrack", "hot_diode")

    def evaluate(hot_rule, name):
        by = collections.defaultdict(list)
        for lab, cat, eo_crack, _ in rows:
            sent = crack_sent[cat] if lab == "crack" else hot_rule(eo_crack)
            by[cat].append(M.sentence_score(sent, refs[cat]))
        raw, f1, m = raw_of(by)
        print("%-28s raw %.4f  F1_TEXT %.4f  %s" % (name, raw, f1, {k: round(v, 3) for k, v in sorted(m.items())}), flush=True)
        return raw

    cnt = collections.Counter((cat, eo) for lab, cat, eo, _ in rows if lab == "hotspot")
    print("hotspot（類別, EO 有 crack）：", dict(cnt))
    evaluate(lambda eo: R["hotspot_eo_crack"] if eo else R["hotspot_eo_ok"], "現行規則")
    # 候選折衷句：訓練集所有不同的 hotspot 根因句
    pool = sorted({r for lab, _, _, r in rows if lab == "hotspot" and r})
    scored = []
    for s in pool:
        v = [M.sentence_score(s, refs[c]) for c in hot_cats]
        scored.append((len(v) / sum(1 / max(x, 1e-6) for x in v), s, v))
    scored.sort(reverse=True)
    print("對三個 hotspot 類別調和平均最高的句子：")
    for h, s, v in scored[:5]:
        print("   %.3f %s %s" % (h, [round(x, 3) for x in v], s))
    best = scored[0][1]
    evaluate(lambda eo: best, "全部用最佳折衷句")
    evaluate(lambda eo: R["hotspot_eo_crack"] if eo else best, "EO 有 crack→破裂句，否則折衷句")
    # EO 沒 crack 時，在「隱裂句」和各候選之間找最佳（只換這一種情況）
    best_raw, best_s = -1, None
    for _, s, _ in scored[:40]:
        r = evaluate(lambda eo, s=s: R["hotspot_eo_crack"] if eo else s, "  候選（EO 沒 crack 用）") if False else None
    for _, s, _ in scored[:40]:
        by = collections.defaultdict(list)
        for lab, cat, eo_crack, _ in rows:
            sent = crack_sent[cat] if lab == "crack" else (R["hotspot_eo_crack"] if eo_crack else s)
            by[cat].append(M.sentence_score(sent, refs[cat]))
        r = raw_of(by)[0]
        if r > best_raw:
            best_raw, best_s = r, s
    print("EO 沒 crack 時最佳句（raw %.4f）：%s" % (best_raw, best_s))


if __name__ == "__main__":
    main()
