# -*- coding: utf-8 -*-
"""用官方 BERTScore 設定（bert-base-chinese、第 8 層、rescale）重新挑根因句。

官方單句分數 s = 與「該 GT 所屬成因類別的每個參考描述」比較後取最高分。
參考描述不公開，這裡用訓練集同類別的句子代替；為了不高估，計算候選句的分數時
先把候選句本身從參考描述中拿掉（模擬官方參考描述和我們的句子不完全相同）。

輸出：
  - 每個成因類別最好的句子與預估 s
  - hotspot 的「保險句」：在三個 hotspot 成因類別上的 s 調和平均最高的句子
    （不知道測試集彩色圖 hotspot 屬於哪個成因類別時用）
用法：python pick_reasons_official.py
"""
import glob, json, os, collections
import numpy as np
import official_metric as M

HERE = os.path.dirname(os.path.abspath(__file__))

# 手寫的保險句：把不同成因類別的關鍵描述合在一句裡
HEDGES = [
    "模組板出現破裂，表層與內部導電結構皆受損，屬物理性損害。",
    "該模組表面破損，裂縫延伸至內部導電路徑，屬結構性缺陷。",
    "推測為模組內部隱裂、模組板破裂或旁路二極體異常，使局部電阻上升而產生異常發熱。",
    "研判可能因電池片隱裂、電性異常或部分電池串失效，導致局部電阻上升而產生異常發熱。",
    "推測模組內部隱裂或電性異常，亦可能為旁路二極體導通，使局部溫度異常升高。",
    "疑似模組板破損或內部隱裂造成導電路徑受阻、局部電阻上升，進而形成異常熱點。",
]


def collect():
    by = collections.defaultdict(collections.Counter)
    for mod in ("EO", "IR"):
        for f in glob.glob(os.path.join(M.TRAIN, mod, "label", "*.json")):
            for s in json.load(open(f, encoding="utf-8"))["shapes"]:
                if s["label"] in M.ANOMALY and s.get("reason"):
                    by[M.root_cause_category(s["label"], s["reason"])][s["reason"].strip()] += 1
    return by


def main():
    by = collect()
    sents = sorted({s for c in by.values() for s in c} | set(HEDGES))
    idx = {s: i for i, s in enumerate(sents)}
    scorer = M.bertscorer()
    n = len(sents)
    _, _, F = scorer.score([a for a in sents for _ in sents], [b for _ in sents for b in sents], batch_size=512)
    S = F.numpy().reshape(n, n)            # S[i, j] = rescaled F1(候選 i, 參考 j)
    np.fill_diagonal(S, -9)                # 候選句本身不算參考描述
    est = {}                               # est[cat][cand] = 預估 s（以 GT 出現次數加權）
    for cat, cnt in by.items():
        refs = [idx[s] for s in cnt]
        best_ref = S[:, refs].max(1)       # 每個候選句：與該類別參考描述的最高分
        # 該類別每個 GT 都拿到同一個 s（s 只看候選句與參考描述），所以預估 s 就是 best_ref
        est[cat] = dict(zip(sents, best_ref))
    print("== 各成因類別最好的句子（預估 s，已排除候選句本身）")
    out = {}
    for cat in sorted(by):
        top = sorted(est[cat].items(), key=lambda x: -x[1])[:3]
        print("  %-15s（%d 句參考）" % (cat, len(by[cat])))
        for s, v in top:
            print("     %.4f  %s" % (v, s))
        out[cat] = top[0][0]
    hot = [c for c in by if c.startswith("hot_")]
    print("\n== hotspot 保險句：在 %s 上 s 的調和平均最高" % hot)
    hm = {s: len(hot) / sum(1 / max(est[c][s], 1e-6) for c in hot) for s in sents}
    for s, v in sorted(hm.items(), key=lambda x: -x[1])[:5]:
        print("  調和平均 %.4f  %s  %s" % (v, {c: round(float(est[c][s]), 3) for c in hot}, s))
    out["hot_hedge"] = max(hm, key=hm.get)
    crk = [c for c in by if c.startswith("crack_")]
    print("\n== crack 保險句：在 %s 上 s 的調和平均最高" % crk)
    hm = {s: len(crk) / sum(1 / max(est[c][s], 1e-6) for c in crk) for s in sents}
    for s, v in sorted(hm.items(), key=lambda x: -x[1])[:3]:
        print("  調和平均 %.4f  %s  %s" % (v, {c: round(float(est[c][s]), 3) for c in crk}, s))
    out["crack_hedge"] = max(hm, key=hm.get)
    cur = json.load(open(os.path.join(HERE, "reasons.json"), encoding="utf-8"))
    print("\n== 目前使用的句子在各類別的預估 s")
    for k in ("crack", "hotspot_eo_crack", "hotspot_eo_ok"):
        s = cur[k]
        print("  %-17s %s  %s" % (k, {c: round(float(est[c].get(s, np.nan)), 3) if s in idx else "n/a" for c in by}, s))
    json.dump(out, open(os.path.join(HERE, "reasons_by_cause.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote reasons_by_cause.json")


if __name__ == "__main__":
    main()
