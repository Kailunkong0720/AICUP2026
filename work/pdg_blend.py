# -*- coding: utf-8 -*-
"""palette-DG（hot_pdg）混合分析（10/22）。

Codex 的候選：彩色選片 = (1 − w) × rank(主版本 mix) + w × rank(hot_pdg)，取前 900；w = 0.25 → 排行榜 hotspot +0.0030。
這裡：① 重現 w = 0.25 的選片並和 Codex 候選檔比對；② 用估算公式（已知假 1 成真、已知真 45% 真、每 1 個真 hotspot ≈ 0.00086）
拆解 +0.0030 中「已知部分」和「其他面板」各占多少；③ 列出其他 w 的換片與已知部分估算。
用法：python pdg_blend.py [field=hot_pdg]
"""
import json, os, sys
import numpy as np
from screen import _load

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
C_PER = 0.00086


def rank01(x):
    x = np.asarray(x)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def blend_select(d, keys, sel, field, w, n=900):
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    s = (1 - w) * rank01(mix) + w * rank01(np.array([d[k][j][field] for k, j in keys]))
    return {keys[i] for i in np.argsort(-s, kind="stable")[:n]}


def codex_set(keys_set):
    """Codex 候選檔中的彩色 hotspot → (key, j)：以外框比對 eoFixA（主版本）的 hotspot 與 sel 檔面板。"""
    A = json.load(open(os.path.join(ROOT, "submission_TC_consq_eoFixA.json"), encoding="utf-8"))
    X = json.load(open(__import__("ext_path").dev(r"D:\codextaiyang\results\submission_pv_palette_dg_candidate.json"), encoding="utf-8"))
    gone = {(k, json.dumps(o["points"])) for k in A for o in A[k] if o["label"] == "hotspot"} - \
           {(k, json.dumps(o["points"])) for k in X for o in X[k] if o["label"] == "hotspot"}
    new = {(k, json.dumps(o["points"])) for k in X for o in X[k] if o["label"] == "hotspot"} - \
          {(k, json.dumps(o["points"])) for k in A for o in A[k] if o["label"] == "hotspot"}
    return gone, new


def main(field="hot_pdg"):
    C = _load()
    d, keys, B = C["d"], C["keys"], C["B"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    gone, new = codex_set(set(keys))
    print("Codex 候選 vs eoFixA：hotspot 換出 %d、換進 %d（全部在彩色圖：%s）" % (
        len(gone), len(new), all("/IR/" in k for k, _ in gone | new)))
    print("%-8s %5s %14s %14s %14s" % ("w", "換片", "換進已知假", "換出已知真", "已知部分估算"))
    for w in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        S = blend_select(d, keys, sel, field, w)
        i, o = S - B, B - S
        li, lo = len(i & C["lf"]), len(o & C["lt"])
        known = C_PER * (0.1 * li - 0.45 * lo)
        extra = ""
        if abs(w - 0.25) < 1e-9:
            extra = "｜實際 +0.0030 → 其他 %d 片換進 / 換出淨多對 %.1f 個" % (len(i) - li, (0.0030 - known) / C_PER)
        print("%-8g %5d %8d（%.2f） %8d（%.2f） %+12.4f %s" % (w, len(i), li, li / max(len(i), 1), lo, lo / max(len(i), 1), known, extra))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("field", "hot_pdg"))
