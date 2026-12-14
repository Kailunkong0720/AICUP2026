# -*- coding: utf-8 -*-
"""彩色面板基本資料（11/27，重現包用）：和 syn_eval.known() 回傳的 d / keys / sel / by 完全相同，
但不讀排行榜反推的已知集檔案（那些只用來評估，換到別台電腦可能不存在）。
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
_C = {}


def load():
    if not _C:
        d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
        keys = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
        sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
        by = {}
        for k, j in keys:
            by.setdefault(k, []).append(j)
        _C.update(d=d, keys=keys, sel=sel, by=by)
    return _C["d"], _C["keys"], _C["sel"], _C["by"]
