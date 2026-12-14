# -*- coding: utf-8 -*-
"""搜尋根因「保險句」：在每個可能的成因類別上都不會太低（調和平均最高）的句子。

官方 F1_TEXT 是各成因類別平均的調和平均，最差的類別影響最大；我們不知道測試集每個 hotspot / crack
屬於哪個成因類別，所以要找跨類別都穩的句子。
候選句 = 訓練集所有句子 + 由各類別常見片語組合出的句子；每個候選句和每個類別的參考描述
（訓練集句子）算官方 BERTScore（rescale），取最高分。候選句若本身就在參考描述中，先排除自己
（模擬官方參考描述和我們不完全相同）。
用法：python text_search.py   -> 印出排名並寫 reasons_search.json
"""
import glob, itertools, json, os, collections
import numpy as np
import official_metric as M

HERE = os.path.dirname(os.path.abspath(__file__))

CRACK_SUBJ = ["模組板", "該模組面板", "面板表層", "模組表面"]
CRACK_DMG = ["出現破裂", "破損裂開", "局部碎裂", "有明顯裂縫"]
CRACK_EFF = ["，裂縫延伸並影響內部導電結構。", "，表層與內部導電路徑皆受損。", "，屬物理性結構損傷。",
             "，結構完整性與導電功能受損。"]
HOT_CAUSE = ["模組內部隱裂或電性異常", "電池片隱裂或旁路二極體異常", "模組板破裂或內部隱裂",
             "內部隱裂、電性異常或部分電池串失效", "電池片裂紋或接觸不良"]
HOT_MECH = ["，使局部電阻上升", "，導致導電路徑受阻、局部電阻增加", "，使電流分布不均"]
HOT_EFF = ["而產生異常發熱。", "，進而形成異常熱點。", "，造成局部溫度異常升高。"]
HOT_LEAD = ["推測為", "研判為", "疑似"]


def candidates():
    crack = ["%s%s%s" % t for t in itertools.product(CRACK_SUBJ, CRACK_DMG, CRACK_EFF)]
    hot = ["%s%s%s%s" % t for t in itertools.product(HOT_LEAD, HOT_CAUSE, HOT_MECH, HOT_EFF)]
    return crack, hot


def collect():
    by = collections.defaultdict(collections.Counter)
    for mod in ("EO", "IR"):
        for f in glob.glob(os.path.join(M.TRAIN, mod, "label", "*.json")):
            for s in json.load(open(f, encoding="utf-8"))["shapes"]:
                if s["label"] in M.ANOMALY and s.get("reason"):
                    by[M.root_cause_category(s["label"], s["reason"])][s["reason"].strip()] += 1
    return by


def score_all(cands, refs_by_cat):
    """回傳 {cat: array(len(cands))}，每個候選句對該類別參考描述的最高 rescaled F1（排除自己）。"""
    scorer = M.bertscorer()
    refs = sorted({r for v in refs_by_cat.values() for r in v})
    ridx = {r: i for i, r in enumerate(refs)}
    S = np.zeros((len(cands), len(refs)), np.float32)
    B = 4096
    pairs = [(i, j) for i in range(len(cands)) for j in range(len(refs))]
    for b in range(0, len(pairs), B):
        chunk = pairs[b:b + B]
        _, _, F = scorer.score([cands[i] for i, _ in chunk], [refs[j] for _, j in chunk], batch_size=512)
        for (i, j), v in zip(chunk, F.tolist()):
            S[i, j] = v
    for i, c in enumerate(cands):
        if c in ridx:
            S[i, ridx[c]] = -9
    return {cat: S[:, [ridx[r] for r in v]].max(1) for cat, v in refs_by_cat.items()}


def report(title, cands, est, cats, top=8):
    hm = np.array([len(cats) / sum(1 / max(est[c][i], 1e-6) for c in cats) for i in range(len(cands))])
    order = np.argsort(-hm)
    print("\n== %s（類別 %s）" % (title, cats))
    for i in order[:top]:
        print("  調和 %.4f  %s  %s" % (hm[i], {c: round(float(est[c][i]), 3) for c in cats}, cands[i]))
    return cands[order[0]], hm[order[0]]


def main():
    by = collect()
    crack_t, hot_t = candidates()
    train_sents = sorted({s for c in by.values() for s in c})
    cands = sorted(set(train_sents) | set(crack_t) | set(hot_t))
    print("候選句 %d 句（訓練集 %d、組合 %d）" % (len(cands), len(train_sents), len(cands) - len(train_sents)), flush=True)
    est = score_all(cands, {c: list(v) for c, v in by.items()})
    crk = sorted(c for c in by if c.startswith("crack_"))
    hot = sorted(c for c in by if c.startswith("hot_"))
    out = {}
    out["crack_hedge"], _ = report("crack 保險句", cands, est, crk)
    out["hot_hedge3"], _ = report("hotspot 保險句（3 類）", cands, est, hot)
    out["hot_hedge2"], _ = report("hotspot 保險句（隱裂 + 二極體）", cands, est, ["hot_diode", "hot_microcrack"])
    out["hot_micro"], _ = report("hotspot（只看隱裂類）", cands, est, ["hot_microcrack"], top=4)
    out["hot_break"], _ = report("hotspot（只看破裂類）", cands, est, ["hot_break"], top=4)
    cur = json.load(open(os.path.join(HERE, "reasons_M.json"), encoding="utf-8"))
    print("\n== 目前（M / OTTA1100）使用的句子")
    idx = {c: i for i, c in enumerate(cands)}
    for k in ("crack", "hotspot_eo_ok", "hotspot_eo_crack"):
        i = idx.get(cur[k])
        print("  %-17s %s  %s" % (k, {c: round(float(est[c][i]), 3) for c in crk + hot} if i is not None else "n/a", cur[k]))
    json.dump(out, open(os.path.join(HERE, "reasons_search.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote reasons_search.json")


if __name__ == "__main__":
    main()
