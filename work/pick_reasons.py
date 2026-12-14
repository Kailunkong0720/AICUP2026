# -*- coding: utf-8 -*-
"""每個異常類別挑一句「和訓練集所有根因句子 BERTScore 平均最高」的句子（medoid）。

官方用 BERTScore-F1 評文字（模型設定以 evaluation kit 為準），這裡用 bert-base-chinese 近似。
訓練集句子重複度很高，挑代表句是穩定的 baseline。
用法：python pick_reasons.py [model=bert-base-chinese]
輸出：reasons.json，並印出前 5 名候選句與平均分數
"""
import glob, json, os, sys, collections
import numpy as np
from bert_score import BERTScorer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


TRAIN = os.path.join(ROOT, "9_16_train_set", "train")


def eo_has_crack(name):
    d = json.load(open(os.path.join(TRAIN, "EO", "label", name), encoding="utf-8"))
    return any(s["label"] == "crack" for s in d["shapes"])


def collect(mod, label, eo_crack=None):
    """eo_crack=True/False 時只收同編號 EO 圖有/沒有 crack 的句子。"""
    c = collections.Counter()
    for f in glob.glob(os.path.join(TRAIN, mod, "label", "*.json")):
        if eo_crack is not None and eo_has_crack(os.path.basename(f)) != eo_crack:
            continue
        for s in json.load(open(f, encoding="utf-8"))["shapes"]:
            if s["label"] == label and s.get("reason"):
                c[s["reason"].strip()] += 1
    return c


def score_matrix(scorer, cands, refs):
    """M[i, j] = BERTScore-F1(cands[i], refs[j])"""
    a = [x for x in cands for _ in refs]
    b = [y for _ in cands for y in refs]
    _, _, F = scorer.score(a, b, batch_size=256)
    return F.numpy().reshape(len(cands), len(refs))


def medoid(scorer, title, c, cand_pool=None):
    refs = list(c)
    w = np.array([c[s] for s in refs], np.float64)
    cands = cand_pool or refs
    avg = (score_matrix(scorer, cands, refs) * w[None]).sum(1) / w.sum()   # 依出現次數加權
    order = np.argsort(-avg)
    print("== %s（%d 句參考）" % (title, int(w.sum())))
    for i in order[:3]:
        print("  %.4f  %s" % (avg[i], cands[i]))
    return cands[order[0]], avg[order[0]]


def main(model_type):
    scorer = BERTScorer(model_type=model_type, lang="zh", device="cuda")
    out = {}
    out["crack"], _ = medoid(scorer, "crack", collect("EO", "crack"))
    all_hot = collect("IR", "hotspot")
    out["hotspot"], s_all = medoid(scorer, "hotspot（不分情況，一句）", all_hot)
    # 同編號 EO 圖有 crack -> 熱點根因幾乎都是「模組板破裂」；沒有 -> 幾乎都是「隱裂 / 電性異常」
    pool = list(all_hot)
    hc = collect("IR", "hotspot", eo_crack=True)
    hn = collect("IR", "hotspot", eo_crack=False)
    out["hotspot_eo_crack"], s1 = medoid(scorer, "hotspot｜EO 有 crack", hc, pool)
    out["hotspot_eo_ok"], s0 = medoid(scorer, "hotspot｜EO 無 crack", hn, pool)
    n1, n0 = sum(hc.values()), sum(hn.values())
    single = (score_matrix(scorer, [out["hotspot"]], list(hc)) @ np.array(list(hc.values())) +
              score_matrix(scorer, [out["hotspot"]], list(hn)) @ np.array(list(hn.values()))) / (n1 + n0)
    print("hotspot 期望 BERTScore：一句 %.4f -> 依 EO 分兩句 %.4f"
          % (float(single[0]), (s1 * n1 + s0 * n0) / (n1 + n0)))
    json.dump(out, open(os.path.join(HERE, "reasons.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote reasons.json")


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    main(opts.get("model", "bert-base-chinese"))
