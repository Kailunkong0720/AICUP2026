# -*- coding: utf-8 -*-
"""產生 test_kinds.json（每張測試圖的類別），11/21 補成腳本以便重現（原檔是 11/17 臨時建立，這個規則逐筆相同）。
規則和流程裡的 fg 裁切（build_fg_refined_submission.py）相同：EO 看路徑；IR 用 is_color 判斷彩色；
灰階 IR 的面板短邊中位數 < 40 px → 密集（IRgray_dense），否則近拍（IRgray_close）。
用法：python make_test_kinds.py [file=FINAL_submission_IRsp3_clip.json] → test_kinds.json
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from build_fg_refined_submission import is_color, imread, short_side


def main(fn):
    S = json.load(open(os.path.join(ROOT, fn), encoding="utf-8"))
    out = {}
    for k in sorted(S):
        if "/EO/" in k:
            out[k] = "EO"
        elif is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))):
            out[k] = "IRcol_dense"
        else:
            out[k] = "IRgray_dense" if short_side(S[k]) < 40 else "IRgray_close"
    json.dump(out, open(os.path.join(HERE, "test_kinds.json"), "w"), indent=0)
    import collections
    print(dict(collections.Counter(out.values())))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("file", "FINAL_submission_IRsp3_clip.json"))
