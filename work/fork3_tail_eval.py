# -*- coding: utf-8 -*-
"""[fork-3] 12/01：CX80 之後還能選到真 hotspot 的合併分數 —— 上色訓練集真標籤的離線評估（只用 CPU）。
資料（訓練 IR 用測試色盤上色、整片面板真標籤，外部模型都沒看過 AICUP 標籤）：
  runs/conan_synth_pvhsd.csv（label、dt、pvhsd = PV-HSD YOLO11m 面板內最強信心、pvhsd_top3、pvhsd_cnt）
  runs/conan_synth_hsa.csv（hsa_r0）、runs/main_synth_pvhsd_p2.csv（pvhsd_p2）、runs/main_synth_pvhsd_v1.csv（pvhsd_v1）
  runs/pvpanel_all_xc.npy（PV-HSD 面板模型全資料版）、runs/pvpanel_v2_split_s{0,1,2}_xc.npy（v2，三 seed 平均）
組合：上述欄位任選 2～5 個的等權排名平均（同 conan_cx_build：Σ pct_rank / n）。
指標：
  AP（全部、三組場地 fold 0/1/2 —— fold 0 = G02/G10/G06 遠拍、1 = G04 近拍、2 = G01/G03/G09/G08）
  尾段準度：先拿掉 f3（dt + pvhsd + hsa_r0）排名前 T 的面板（模擬 CX 已選走前段），在剩下的面板中依組合取前 K 的命中率；
           T ∈ {300, 600, 1000}、K ∈ {20, 50}；三組場地各自做（每場地 T 依場地面板數等比例縮放）再平均，避免 G02 同一片面板主導。
用法：python fork3_tail_eval.py [top=25]
"""
import csv, itertools, json, os, sys
import numpy as np
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(HERE, "runs")


def load():
    R = list(csv.DictReader(open(os.path.join(RUNS, "conan_synth_pvhsd.csv"), encoding="utf-8")))
    key = [(r["image"], r["panel"]) for r in R]
    S = {"dt": np.array([float(r["dt"]) for r in R]), "pvhsd": np.array([float(r["pvhsd"]) for r in R]),
         "pvhsd_top3": np.array([float(r["pvhsd_top3"]) for r in R]), "pvhsd_cnt": np.array([float(r["pvhsd_cnt"]) for r in R])}
    y = np.array([int(r["label"]) for r in R])
    for fn, col in (("conan_synth_hsa.csv", "hsa_r0"), ("main_synth_pvhsd_p2.csv", "pvhsd_p2"), ("main_synth_pvhsd_v1.csv", "pvhsd_v1")):
        D = {(r["image"], r["panel"]): float(r[col]) for r in csv.DictReader(open(os.path.join(RUNS, fn), encoding="utf-8"))}
        assert len(D) == len(key), fn
        S[col] = np.array([D[k] for k in key])
    S["pvpanel"] = np.load(os.path.join(RUNS, "pvpanel_all_xc.npy"))
    S["pvpanel_v2"] = np.mean([np.load(os.path.join(RUNS, "pvpanel_v2_split_s%d_xc.npy" % s)) for s in range(3)], 0)
    assert all(len(v) == len(y) for v in S.values())
    img = np.array([k[0] for k in key])
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    fold = np.full(len(y), -1)
    for f in ("0", "1", "2"):
        fold[np.isin(img, folds[f])] = int(f)
    return S, y, fold


def ap(y, s):
    o = np.argsort(-s); prec = np.cumsum(y[o]) / np.arange(1, len(o) + 1)
    return float((prec * y[o]).sum() / max(y.sum(), 1))


def tail(y, s, f3, T, K):
    keep = np.ones(len(y), bool); keep[np.argsort(-f3, kind="stable")[:T]] = False
    idx = np.where(keep)[0]; top = idx[np.argsort(-s[idx], kind="stable")[:K]]
    return float(y[top].mean())


def main(top=25):
    S, y, fold = load()
    R = {k: pct_rank(v) for k, v in S.items()}
    f3 = (R["dt"] + R["pvhsd"] + R["hsa_r0"]) / 3
    names = ["dt", "pvhsd", "hsa_r0", "pvpanel", "pvpanel_v2", "pvhsd_p2", "pvhsd_v1"]
    combos = [c for n in range(1, 6) for c in itertools.combinations(names, n)]
    N = len(y); print("面板 %d、hotspot %d；各 fold 正樣本 %s" % (N, y.sum(), [int(y[fold == f].sum()) for f in (0, 1, 2)]))
    rows = []
    for c in combos:
        s = sum(R[k] for k in c) / len(c)
        aps = [ap(y[fold == f], s[fold == f]) for f in (0, 1, 2)]
        tl = []
        for T in (300, 600, 1000):
            for K in (20, 50):
                v = []
                for f in (0, 1, 2):
                    m = fold == f; Tf = int(round(T * m.sum() / N)); Kf = max(5, int(round(K * m.sum() / N)))
                    v.append(tail(y[m], s[m], f3[m], Tf, Kf))
                tl.append(np.mean(v))
        rows.append((c, ap(y, s), aps, tl))
    f3row = [r for r in rows if r[0] == ("dt", "pvhsd", "hsa_r0")][0]
    print("f3 基準：AP %.3f｜fold AP %s｜尾段 %s" % (f3row[1], np.round(f3row[2], 3), np.round(f3row[3], 3)))
    print("\n依「尾段平均（T 300/600/1000 × K 20/50、三場地平均）」排序：")
    print("%-48s %6s %20s %8s %s" % ("組合", "AP", "fold AP 0/1/2", "尾段均", "尾段 T300K20 T300K50 T600K20 T600K50 T1000K20 T1000K50"))
    for c, a, aps, tl in sorted(rows, key=lambda r: -np.mean(r[3]))[:top]:
        print("%-48s %6.3f %20s %8.3f %s" % ("+".join(c), a, " ".join("%.3f" % x for x in aps), np.mean(tl), " ".join("%.3f" % x for x in tl)))
    json.dump([dict(combo=list(c), ap=a, fold_ap=aps, tail=tl) for c, a, aps, tl in rows],
              open(os.path.join(RUNS, "fork3_tail_eval.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("top", 25)))
