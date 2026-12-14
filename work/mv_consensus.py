# -*- coding: utf-8 -*-
"""多視角一致化：同一片實體面板在不同畫面的 hotspot 標籤要一致（10/27）。

依據（mv_train_check.py）：訓練集同 group 連拍畫面以 SIFT + RANSAC 單應性對齊後，對應面板的 GT hotspot 標籤
2,262 對中只有 1 對不同 → 標註跨畫面一致、對應正確；多視角平均排序在 G02 前 R 片 179 → 188。
測試彩色（mv_register.py）：72% 面板有跨畫面對應，目前選片在對應對中 28% 不一致（220 對）。

一致化程序（訓練與測試同一套）：
  1. 對應配對用 union-find 連成群組（= 同一片實體面板的所有視角）
  2. 只處理「標籤不一致」的群組：群組分數 = 各視角排名分數（0～1）的平均
  3. 依群組分數由高到低：決定整組是 hotspot 或都不是；門檻 τ 讓總 hotspot 數不變（加入 = 移除）
用法：
  python mv_consensus.py train      訓練集驗證（fold 模型分數，前 R 片選取後一致化）
  python mv_consensus.py test       彩色測試：產生候選檔 submission_TC_mv_<base>.json
"""
import json, os, sys
import numpy as np

import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))


class UF:
    def __init__(self):
        self.p = {}

    def f(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x

    def u(self, a, b):
        self.p[self.f(a)] = self.f(b)


def groups_from(pairs):
    uf = UF()
    for a, b in pairs:
        uf.u(a, b)
    g = {}
    for x in list(uf.p):
        g.setdefault(uf.f(x), []).append(x)
    return [v for v in g.values() if len(v) >= 2]


def consensus(labels, score, groups, max_size=12):
    """labels / score：dict 面板 → 0/1、0～1 排名分數。回傳新 labels 與（加入, 移除）。"""
    new = dict(labels)
    mixed = []
    for g in groups:
        if len(g) > max_size:          # 鏈太長可能是錯接，跳過
            continue
        ls = [labels[x] for x in g]
        if 0 < sum(ls) < len(ls):
            mixed.append((float(np.mean([score[x] for x in g])), g))
    if not mixed:
        return new, 0, 0
    mixed.sort(key=lambda t: -t[0])
    # 目前 hotspot 數在這些群組內的總和；依群組分數由高到低整組設為 hotspot，直到用完同樣的數量
    budget = sum(labels[x] for _, g in mixed for x in g)
    for _, g in mixed:
        for x in g:
            new[x] = 0
    used = 0
    for _, g in mixed:
        if used + len(g) <= budget:
            for x in g:
                new[x] = 1
            used += len(g)
    # 名額沒用完（整組放不進）→ 用排名最高的單片補足
    if used < budget:
        rest = sorted((x for _, g in mixed for x in g if new[x] == 0), key=lambda x: -score[x])
        for x in rest[:budget - used]:
            new[x] = 1
    add = sum(1 for x in new if new[x] and not labels[x]); rem = sum(1 for x in new if labels[x] and not new[x])
    return new, add, rem


def run_train():
    import mv_train_check as T
    import gray_val as GV
    import hotspot_cls as H
    import cv2, glob, csv
    from pdg_blend import rank01
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    shapes = {}
    for f in sorted(glob.glob(os.path.join(T.SRC, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        shapes[i] = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    GV.evaluate(T.BASE, verbose=False)
    X, y, ids_all, folds = GV._DATA["X"], GV._DATA["y"], GV._DATA["ids"], GV._DATA["folds"]
    offset, n = {}, 0
    for i in sorted(shapes):
        offset[i] = n; n += len(shapes[i])
    sift, bf = cv2.SIFT_create(nfeatures=3000), cv2.BFMatcher(cv2.NORM_L2)
    for k in GV.FOLDS:
        m = np.where(np.isin(ids_all, folds[k]))[0]
        s = GV.scores(T.BASE, k, X, np.isin(ids_all, folds[k])); r = rank01(s)
        yk = y[m]; R = int(yk.sum())
        lab = {int(g): 0 for g in m}
        for t in np.argsort(-r)[:R]:
            lab[int(m[t])] = 1
        sc = {int(g): float(r[t]) for t, g in enumerate(m)}
        ids = sorted(set(ids_all[m]))
        by_g = {}
        for i in ids:
            by_g.setdefault(grp.get(i, "?"), []).append(i)
        pairs = []
        for g, gi in by_g.items():
            for ia, ib, corr in T.register(sorted(gi), shapes, sift, bf):
                pairs += [(offset[ia] + a, offset[ib] + b) for a, b in corr]
        new, add, rem = consensus(lab, sc, groups_from(pairs))
        truth = {int(g): int(y[g]) for g in m}
        hit0 = sum(truth[x] for x in lab if lab[x]); hit1 = sum(truth[x] for x in new if new[x])
        print("fold %s：選 %d 片（R）；一致化 加入 %d、移除 %d → 對中 %d → %d（%+d）" % (k, R, add, rem, hit0, hit1, hit1 - hit0), flush=True)


def run_test(base_path, out_name):
    from p790_quota import match
    from pdg_blend import rank01
    from screen import _load
    C = _load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    reasons = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    S = json.load(open(base_path, encoding="utf-8"))
    pairs = json.load(open(os.path.join(HERE, "mv_pairs_color.json")))
    # 每片彩色面板的連續分數：0.75 rank(主版本 mix) + 0.25 rank(palette-DG)
    sc_all = 0.75 * rank01(np.array([sel[k][j]["mix"] for k, j in keys])) + 0.25 * rank01(np.array([d[k][j]["hot_pdg"] for k, j in keys]))
    sc_kj = {kj: float(v) for kj, v in zip(keys, sc_all)}
    obj2kj = {}
    for k in {k for k, _ in keys}:
        js = [j for j, o in enumerate(d[k]) if o.get("color")]
        ix = [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot")]
        for a, b in match([S[k][i] for i in ix], [sel[k][j]["points"] for j in js]).items():
            obj2kj[(k, ix[a])] = (k, js[b])
    nodes = [(p["a"], i) for p in pairs for i, _ in p["corr"]] + [(p["b"], j) for p in pairs for _, j in p["corr"]]
    links = [((p["a"], i), (p["b"], j)) for p in pairs for i, j in p["corr"]]
    links = [(a, b) for a, b in links if a in obj2kj and b in obj2kj]
    groups = groups_from(links)
    lab = {x: int(S[x[0]][x[1]]["label"] == "hotspot") for g in groups for x in g}
    sc = {x: sc_kj[obj2kj[x]] for g in groups for x in g}
    print("群組 %d 個（%d 片面板），大小分布 %s" % (len(groups), sum(len(g) for g in groups), np.bincount([min(len(g), 12) for g in groups])[2:]))
    new, add, rem = consensus(lab, sc, groups)
    changed = [x for x in new if new[x] != lab[x]]
    ins = {obj2kj[x] for x in changed if new[x]}; outs = {obj2kj[x] for x in changed if not new[x]}
    print("一致化：加入 %d、移除 %d；加入的已知假 %d、已知真 %d｜移除的已知假 %d、已知真 %d" % (
        add, rem, len(ins & C["lf"]), len(ins & C["lt"]), len(outs & C["lf"]), len(outs & C["lt"])))
    li, lo = len(ins & C["lf"]), len(outs & C["lt"])
    print("估算公式已知部分（加入已知假 × 0.1 − 移除已知真 × 0.45 …）：%+.4f；另：移除已知假 %d、加入已知真 %d 是加分方向" % (
        0.00086 * (0.1 * li - 0.45 * lo), len(outs & C["lf"]), len(ins & C["lt"])))
    out = json.loads(json.dumps(S))
    for (k, i) in changed:
        o = out[k][i]
        if new[(k, i)]:
            crack = any(x["label"] == "crack" for x in out.get(k.replace("/IR/", "/EO/"), []))
            o["label"] = "hotspot"; o["reason"] = reasons["hotspot_eo_crack" if crack else "hotspot_eo_ok"]
        else:
            o["label"] = "solar_panel"; o.pop("reason", None)
    path = os.path.join(ROOT, "submission_TC_mv_%s.json" % out_name)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    hs = sum(1 for v in out.values() for o in v if o["label"] == "hotspot")
    print("→ %s；hotspot 總數 %d" % (os.path.basename(path), hs))


def run_noise(sigmas=(0.0, 0.02, 0.04, 0.06), draws=20):
    """訓練集：在 fold 分數加入各視角獨立的雜訊（模擬彩色上的判斷不穩），使對應面板間的選片不一致比例接近測試的 28%，
    比較「選前 R 片」與「選前 R 片後一致化」的對中數。"""
    import mv_train_check as T
    import gray_val as GV
    import cv2, glob, csv
    from pdg_blend import rank01
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    shapes = {}
    for f in sorted(glob.glob(os.path.join(T.SRC, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        shapes[i] = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
    GV.evaluate(T.BASE, verbose=False)
    X, y, ids_all, folds = GV._DATA["X"], GV._DATA["y"], GV._DATA["ids"], GV._DATA["folds"]
    offset, n = {}, 0
    for i in sorted(shapes):
        offset[i] = n; n += len(shapes[i])
    sift, bf = cv2.SIFT_create(nfeatures=3000), cv2.BFMatcher(cv2.NORM_L2)
    for k in ("0", "1"):
        m = np.where(np.isin(ids_all, folds[k]))[0]
        r0 = rank01(GV.scores(T.BASE, k, X, np.isin(ids_all, folds[k])))
        yk = y[m]; R = int(yk.sum())
        by_g = {}
        for i in sorted(set(ids_all[m])):
            by_g.setdefault(grp.get(i, "?"), []).append(i)
        links = []
        for g, gi in by_g.items():
            for ia, ib, corr in T.register(sorted(gi), shapes, sift, bf):
                links += [(offset[ia] + a, offset[ib] + b) for a, b in corr]
        groups = groups_from(links)
        pos = {int(g): t for t, g in enumerate(m)}
        for sg in sigmas:
            gains, incs, base_hits = [], [], []
            for dr in range(draws):
                rng = np.random.default_rng(dr)
                r = rank01(r0 + rng.normal(0, sg, len(r0))) if sg else r0
                lab = {int(g): 0 for g in m}
                for t in np.argsort(-r)[:R]:
                    lab[int(m[t])] = 1
                sc = {int(g): float(r[t]) for t, g in enumerate(m)}
                inc = [lab[a] != lab[b] for a, b in links if a in pos and b in pos]
                both = [lab[a] and lab[b] for a, b in links if a in pos and b in pos]
                new, add, rem = consensus(lab, sc, groups)
                h0 = sum(int(y[x]) for x in lab if lab[x]); h1 = sum(int(y[x]) for x in new if new[x])
                gains.append(h1 - h0); base_hits.append(h0)
                incs.append(sum(inc) / max(sum(inc) + sum(both), 1))
                if not sg:
                    break
            print("fold %s 雜訊 σ=%.2f：對應對不一致 %.0f%%；選前 R 對中 %.1f → 一致化增減 %+.1f（範圍 %+d～%+d）" % (
                k, sg, 100 * np.mean(incs), np.mean(base_hits), np.mean(gains), min(gains), max(gains)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        run_train()
    elif sys.argv[1] == "noise":
        run_noise()
    else:
        run_test(os.path.join(ROOT, "FINAL_submission_fg_col0.5t_gadq.json"), "fgcol05t")
