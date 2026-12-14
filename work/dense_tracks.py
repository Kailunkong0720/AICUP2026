# -*- coding: utf-8 -*-
"""灰階密集圖（只在 Private）的多視角軌跡一致性分析（10/28）。

依據：灰階標註跨畫面一致（訓練 G02 4,504 組連結 100% 同為 hotspot；G04、G03 也 100%），
離線（mv_train_check.py，fold 模型、留一場景）G02 多視角平均：前 190 片對中 179 → 188。
彩色不適用（彩色調色盤每張自動調整，GT 只標明顯的畫面；Codex 整軌平均 Public −0.0755）。
軌跡 = mv_pairs_gray_dense.json 的面板對應（索引 = 提交檔物件索引）做 union-find。
用法：python dense_tracks.py            列出含 hotspot 的軌跡、矛盾軌跡與各成員分數
"""
import json, os, sys, collections
import numpy as np
from p790_quota import match

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FINAL = os.path.join(ROOT, "FINAL_submission_fg_strip_or_dense.json")


def tracks(pairs_file="mv_pairs_gray_dense.json"):
    par = {}

    def f(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for p in json.load(open(os.path.join(HERE, pairs_file))):
        for i, j in p["corr"]:
            par[f((p["a"], i))] = f((p["b"], j))
    tr = collections.defaultdict(list)
    for x in list(par):
        tr[f(x)].append(x)
    return list(tr.values())


def scores(S, d, keys):
    """提交檔物件 (k, i) → preds_test_tta 的分數欄位。"""
    out = {}
    for k in keys:
        js = [j for j, o in enumerate(d[k]) if "hot" in o]
        ix = [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot")]
        for a, b in match([S[k][i] for i in ix], [d[k][j]["points"] for j in js]).items():
            o = d[k][js[b]]
            out[(k, ix[a])] = (o.get("hot_gbest8", 0), o.get("hot_m30_4", 0), o.get("hot_gadq", 0))
    return out


def main():
    S = json.load(open(FINAL, encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    T = tracks()
    keys = {k for t in T for k, _ in t}
    sc = scores(S, d, keys)
    dense_imgs = [k for k, v in S.items() if "/IR/" in k and not any(o.get("color") for o in d.get(k, []))
                  and sum(1 for o in v if o["label"] in ("solar_panel", "hotspot")) >= 60]
    hot_all = {(k, i) for k in dense_imgs for i, o in enumerate(S[k]) if o["label"] == "hotspot"}
    in_tr = {x for t in T for x in t}
    print("密集圖 %d 張；hotspot %d 片，其中在軌跡內 %d 片；軌跡 %d 條" % (len(dense_imgs), len(hot_all), len(hot_all & in_tr), len(T)))
    mixed = []
    for t in T:
        lab = [S[k][i]["label"] for k, i in t]
        if "hotspot" in lab:
            nh = lab.count("hotspot")
            mix = 2 / 3 * np.array([sc.get(x, (0, 0, 0))[0] for x in t]) + 1 / 3 * np.array([sc.get(x, (0, 0, 0))[1] for x in t])
            mixed.append((nh, len(t), float(mix.mean()), t, mix))
    mixed.sort(key=lambda m: -m[2])
    print("含 hotspot 的軌跡 %d 條：全部一致 %d 條、矛盾 %d 條" % (len(mixed), sum(m[0] == m[1] for m in mixed), sum(m[0] < m[1] for m in mixed)))
    for nh, n, mm, t, mix in mixed:
        print("  hotspot %2d / %2d 個視角，平均混合分數 %.3f；選中者 %s；未選者 %s" % (
            nh, n, mm,
            np.round(sorted([m for (k, i), m in zip(t, mix) if S[k][i]["label"] == "hotspot"], reverse=True), 2).tolist(),
            np.round(sorted([m for (k, i), m in zip(t, mix) if S[k][i]["label"] != "hotspot"], reverse=True), 2).tolist()))
    json.dump([[[k, i] for k, i in m[3]] for m in mixed], open(os.path.join(HERE, "dense_hot_tracks.json"), "w"))


if __name__ == "__main__":
    main()
