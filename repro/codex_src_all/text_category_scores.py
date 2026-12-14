"""Per-sentence BERTScore against each root-cause category, with the platform's settings
(bert-base-chinese, layer 8, zh, baseline rescale, no IDF).

Categories and references are approximated from the training labels with the original pipeline's
keyword rule (official categories/references are hidden).  For each sentence used in the current
submission and for every distinct training sentence, prints s = max F1 over the category's
references, so we can see which category our fixed sentences score low on.
"""
import glob, json, os, re, collections
import numpy as np

TRAIN = __import__("os").path.join(__import__("codex_paths").AICUP, "9_16_train_set", "train")
SUB = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "submission_pv_a0257_top17_fg_eo0.5_irc0.5_irdorig_colorig.json")
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "text_category_scores.json")


def category(label, reason):
    r = reason or ""
    if label == "crack":
        if re.search("表面|表層|缺損|缺口|局部碎裂|非污|非附著|非汙", r) and not re.search("導電", r):
            return "crack_surface"
        return "crack_break"
    if re.search("二極體|電池串", r):
        return "hot_diode"
    if re.search("隱裂|電性|微裂|接觸電阻", r):
        return "hot_microcrack"
    return "hot_break"


def main():
    from bert_score import BERTScorer
    refs = collections.defaultdict(collections.Counter)
    for mod in ("EO", "IR"):
        for f in glob.glob(os.path.join(TRAIN, mod, "label", "*.json")):
            for s in json.load(open(f, encoding="utf-8"))["shapes"]:
                if s["label"] in ("hotspot", "crack") and s.get("reason"):
                    refs[category(s["label"], s["reason"])][s["reason"].strip()] += 1
    for c, cnt in refs.items():
        print(f"{c:15s} {sum(cnt.values()):5d} labels, {len(cnt):3d} distinct sentences; top: {cnt.most_common(1)[0][0]}")
    sub = json.load(open(SUB, encoding="utf-8"))
    used = collections.Counter(o.get("reason") for v in sub.values() for o in v if o["label"] != "solar_panel")
    cands = [s for s in used if s] + [s for c in refs for s, _ in refs[c].most_common(8)]
    cands = list(dict.fromkeys(cands))
    scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True, device="cuda")
    table = {}
    for s in cands:
        row = {}
        for c, cnt in refs.items():
            r = list(cnt)
            _, _, F = scorer.score([s] * len(r), r)
            row[c] = float(F.max())
        table[s] = row
    json.dump({"refs": {c: dict(v) for c, v in refs.items()}, "scores": table, "used": {str(k): v for k, v in used.items()}},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cats = sorted(refs)
    print("\n" + " " * 6 + " ".join(f"{c[:13]:>13s}" for c in cats) + "  sentence")
    for s, row in table.items():
        tag = f"USED x{used[s]}" if s in used else ""
        print(f"{tag:>6s} " + " ".join(f"{row[c]:13.3f}" for c in cats) + "  " + s[:40])


if __name__ == "__main__":
    main()
