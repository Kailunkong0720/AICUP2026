# -*- coding: utf-8 -*-
"""多視角一致性訓練 → 灰階測試面板分數 hot_gmvc（10/27）。
設定與離線驗證相同（mv_consist_train.py：G02 +8.6、G04 +12 對中，3 seed 全進步）：ConvNeXt-Tiny-22k、lr 1e-4、
blur+shift、λ = 1、12 輪、seed 0/1/2。標註 = 全部訓練面板；一致性配對 = 灰階測試圖（近拍 + 密集）的跨畫面對應。
輸出：runs/mvc_gray_s{seed}.pt、side_hot_gmvc.json（3 seed 平均，所有灰階 IR 面板）
用法：python mv_consist_gray.py [seeds=0,1,2]
"""
import os
os.environ.setdefault("HOTSPOT_AUG", "blur,shift")
import json, sys
import numpy as np
import torch
import hotspot_cls as H
from mv_consist_color import train_one_full

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def gray_crops_and_pairs():
    from p790_quota import match
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_col0.5t_gadq.json"), encoding="utf-8"))
    keys = [(k, j) for k in sorted(d) if "/IR/" in k and not any(o.get("color") for o in d[k]) for j, o in enumerate(d[k]) if "hot" in o]
    pos = {kj: n for n, kj in enumerate(keys)}
    X = []
    for k in sorted({k for k, _ in keys}):
        v = d[k]
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [o["points"] for o in v if "hot" in o])
        X += [H.make_input(gray, o["points"], med, std) for o in v if "hot" in o]
    X = np.stack(X)
    obj2kj = {}
    for k in {k for k, _ in keys}:
        js = [j for j, o in enumerate(d[k]) if "hot" in o]
        ix = [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot")]
        for a, b in match([S[k][i] for i in ix], [d[k][j]["points"] for j in js]).items():
            obj2kj[(k, ix[a])] = (k, js[b])
    P = []
    for name in ("gray_close", "gray_dense"):
        for p in json.load(open(os.path.join(HERE, "mv_pairs_%s.json" % name))):
            for i, j in p["corr"]:
                a, b = obj2kj.get((p["a"], i)), obj2kj.get((p["b"], j))
                if a and b:
                    P.append((pos[a], pos[b]))
    return keys, X, P


def main(seeds):
    torch.cuda.set_per_process_memory_fraction(0.9)
    H.set_crop(64, 96); H.set_margin(0)
    Xt, yt, _ = H.load_dataset()
    keys, Xg, P = gray_crops_and_pairs()
    print("訓練面板 %d（hotspot %d）；灰階測試面板 %d；灰階多視角配對 %d 組" % (len(yt), int(yt.sum()), len(Xg), len(P)), flush=True)
    X = np.concatenate([Xt, Xg.astype(Xt.dtype)]); y = np.concatenate([yt, np.zeros(len(Xg), yt.dtype)])
    tr = np.r_[np.ones(len(yt), bool), np.zeros(len(Xg), bool)]
    pairs = [(len(yt) + a, len(yt) + b) for a, b in P]
    scores = []
    for s in seeds:
        sc_path = os.path.join(HERE, "runs", "mvc_gray_s%d_scores.npy" % s)
        if os.path.exists(sc_path):
            scores.append(np.load(sc_path)); continue
        print("== seed %d" % s, flush=True)
        sc, hist = train_one_full(X, y, tr, pairs, s, save_name="mvc_gray_s%d")
        np.save(sc_path, sc)
        json.dump(hist, open(sc_path.replace("_scores.npy", "_hist.json"), "w"), indent=1)
        scores.append(sc)
    p = np.mean(scores, 0)
    json.dump({"field": "hot_gmvc", "values": [[k, j, round(float(v), 6)] for (k, j), v in zip(keys, p)]},
              open(os.path.join(HERE, "side_hot_gmvc.json"), "w", encoding="utf-8"))
    print("wrote side_hot_gmvc.json（%d seed，%d 片）；seed 間相關 %s" % (len(scores), len(p), np.round(np.corrcoef(np.stack(scores)), 3).tolist()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main([int(x) for x in o.get("seeds", "0,1,2").split(",")])
