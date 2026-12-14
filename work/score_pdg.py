# -*- coding: utf-8 -*-
"""把 D:\\codextaiyang 的 palette-DG 分類器（Codex 平行實驗）接進我們的流程，當彩色判斷者 hot_pdg。

palette-DG：灰階標註切圖 + 用測試調色盤重新上色的同一張訓練圖（work/color_val/IR）成對訓練，
加一致性損失與 gamma / 雜訊 / 模糊 / 縮放 / 銳化擾動（ConvNeXt-Tiny-22k，全資料 3 seed，9 輪）。
它的候選 submission_pv_palette_dg_candidate.json（75% 主版本彩色排名 + 25% palette-DG 排名，換 182 片）
排行榜 0.8707852（hotspot 0.56274，+0.0030）= 目前最高。
輸入和我們的灰階分類器相同（hotspot_cls.read_gray + make_input，64×96）。
用法：python score_pdg.py   → preds_test_tta.json 彩色面板加 hot_pdg（3 seed 機率平均）
"""
import json, os, sys
import numpy as np
import torch
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODEX = [__import__("ext_path").dev(r"D:\codextaiyang\models\pv_palette_dg\pv_palette_dg_all_s%d.pt") % s for s in (23, 47, 71)]
MINE = [os.path.join(HERE, "runs", "pdg_all_s%d.pt" % s) for s in (101, 202, 303)]
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"


def main(models="codex", field="hot_pdg"):
    MODELS = {"codex": CODEX, "mine": MINE, "all": CODEX + MINE}[models]
    H.set_crop(64, 96); H.set_margin(0)
    p = os.path.join(HERE, "preds_test_tta.json")
    d = json.load(open(p, encoding="utf-8"))
    ms = []
    for f in MODELS:
        m = H.build_model(ARCH)
        m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        ms.append(m.cuda().eval())
    keys = [k for k, v in d.items() if any(o.get("color") for o in v)]
    n = 0
    for k in keys:
        v = d[k]
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [o["points"] for o in v if o.get("color")])
        js = [j for j, o in enumerate(v) if o.get("color")]
        X = np.stack([H.make_input(gray, v[j]["points"], med, std) for j in js])
        P = np.mean([H.predict(m, X) for m in ms], 0)
        for j, s in zip(js, P):
            v[j][field] = round(float(s), 6)
        n += len(js)
    tmp = p + ".tmp"
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(tmp, p)
    print("wrote %s (%d models) for %d color panels in %d images" % (field, len(MODELS), n, len(keys)))


if __name__ == "__main__":
    # models=codex（3 seed，排行榜驗證過）| mine（train_pdg.py 的 3 seed）| all（6 seed）
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("models", "codex"), o.get("field", "hot_pdg"))
