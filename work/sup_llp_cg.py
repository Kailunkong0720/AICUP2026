# -*- coding: utf-8 -*-
"""12/2 主線：LLP（sup_llp.py）+ 電池片網格熱型態特徵（cell_grid_feats.json）。只把特徵表加長，標籤與訓練完全同 sup_llp。
輸出 work/sup_llp_cg_scores.json
"""
import json, os
import numpy as np
import pu_marker as PM
HERE = os.path.dirname(os.path.abspath(__file__))
_orig = PM.features
def features(d, keys, sel):
    X, names, img = _orig(d, keys, sel)
    CG = json.load(open(os.path.join(HERE, "cell_grid_feats.json")))
    fs = sorted(next(iter(next(iter(CG.values())).values())).keys())
    E = np.array([[CG[k][str(j)][f] for f in fs] for k, j in keys], np.float32)
    return np.column_stack([X, E]), names + fs, img
PM.features = features
import sup_llp
_dump = json.dump
def dump(obj, fp, *a, **k):
    if getattr(fp, "name", "").endswith("sup_llp_scores.json"):
        fp.close(); fp = open(os.path.join(HERE, "sup_llp_cg_scores.json"), "w")
    return _dump(obj, fp, *a, **k)
sup_llp.json.dump = dump
if __name__ == "__main__":
    cp = os.path.join(HERE, "sup_llp_scores.json"); bak = open(cp, "rb").read()
    try:
        sup_llp.main()
    finally:
        open(cp, "wb").write(bak)          # 保持原 sup_llp_scores.json 不變（重現鏈第 49 步）
