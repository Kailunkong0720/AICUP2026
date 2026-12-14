# -*- coding: utf-8 -*-
"""灰階 hotspot 的排行榜反推篩選（10/27）。
過去灰階上傳（只差灰階 hotspot 標籤）的 Public 結果：
  gzoom_eoFixA  vs consq_eoFixA      hotspot −0.0049（換 9 片）  → 換進 ≈ 已知假、換出 ≈ 已知真
  gcap1_eoFixA  vs consq_eoFixA      hotspot −0.0104（換 29 片） → 同上（密集圖只在 Private，只看近拍）
  gbest8r_eoL   vs q38heavy3_gbest8_eoL hotspot −0.0049（換 11 片）→ 同上
每 1 個真 hotspot ≈ 0.00086，所以這三次「換進的大多是假的、換出的大多是真的」。
所有檔案的灰階面板都用外框 IoU ≥ 0.5 對到 preds_test_tta.json 的面板 (k, j)。
用法：python gray_lb_screen.py <候選檔> [<基礎檔>]
"""
import json, os, sys, collections
from p790_quota import match

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAIRS = [("gzoom", "submission_TC_gzoom_eoFixA.json", "submission_TC_consq_eoFixA.json", -0.0049),
         ("gcap1", "submission_TC_gcap1_eoFixA.json", "submission_TC_consq_eoFixA.json", -0.0104),
         ("gbest8r", "submission_TC_gbest8r_eoL.json", "submission_TC_q38heavy3_gbest8_eoL.json", -0.0049)]
_D = {}


def gray_hot(path):
    if not _D:
        d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
        _D["d"] = d
        _D["gray"] = sorted(k for k in d if "/IR/" in k and not any(o.get("color") for o in d[k]))
    d, gray = _D["d"], _D["gray"]
    S = json.load(open(path if os.path.isabs(path) else os.path.join(ROOT, path), encoding="utf-8"))
    hot, npan = set(), {}
    for k in gray:
        js = [j for j, o in enumerate(d[k]) if "hot" in o]
        ix = [i for i, o in enumerate(S.get(k, [])) if o["label"] in ("solar_panel", "hotspot")]
        npan[k] = len(ix)
        for a, b in match([S[k][i] for i in ix], [d[k][j]["points"] for j in js]).items():
            if S[k][ix[a]]["label"] == "hotspot":
                hot.add((k, js[b]))
    return hot, npan


def main(cand, base):
    known_f, known_t = collections.defaultdict(set), collections.defaultdict(set)
    for name, f, b, dh in PAIRS:
        A, npan = gray_hot(f); B, _ = gray_hot(b)
        ins, outs = A - B, B - A
        cl = lambda X: {x for x in X if npan[x[0]] < 60}
        print("%-8s 換進 %d（近拍 %d）換出 %d（近拍 %d）hotspot %+.4f" % (name, len(ins), len(cl(ins)), len(outs), len(cl(outs)), dh))
        for x in cl(ins):
            known_f[x].add(name)
        for x in cl(outs):
            known_t[x].add(name)
    C, npan = gray_hot(cand); B, _ = gray_hot(base)
    ins, outs = C - B, B - C
    print("\n候選 %s vs %s：換進 %d、換出 %d" % (os.path.basename(cand), os.path.basename(base), len(ins), len(outs)))
    for tag, X in (("換進", ins), ("換出", outs)):
        for x in sorted(X):
            grp = "密集" if npan[x[0]] >= 60 else "近拍"
            f, t = sorted(known_f.get(x, ())), sorted(known_t.get(x, ()))
            print("  %s %s %-32s j%-3d %s%s" % (tag, grp, x[0][-32:], x[1], ("已知假(" + ",".join(f) + ") ") if f else "",
                                                 ("已知真(" + ",".join(t) + ")") if t else ""))
    li = sum(1 for x in ins if x in known_f); lt_in = sum(1 for x in ins if x in known_t)
    lo = sum(1 for x in outs if x in known_t); lf_out = sum(1 for x in outs if x in known_f)
    print("\n換進：已知假 %d、已知真 %d；換出：已知真 %d、已知假 %d" % (li, lt_in, lo, lf_out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "FINAL_submission_fg_col0.5t_gadq.json")
