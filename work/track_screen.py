# -*- coding: utf-8 -*-
"""彩色 hotspot 的「同一片實體面板跨畫面」結構檢查（11/13 晚）。
來源：RARE-VISION 2026 前段隊伍（VISTA、MINDH、GALAR）最大的增益都來自結構化解碼（事件要符合時間 / 解剖順序的限制），
不是分類器本身。對應到我們：彩色 GT 不跨畫面一致（Codex 整軌平均 −0.0755），標註者只在部分畫面標同一片熱面板 →
同一條軌跡（同一片實體面板的多個視角）若被我們選了好幾次，次要的那幾次可能是假陽性。
這裡只做「篩選」（排行榜反推的已知真 / 已知假只拿來評估規則，不拿來改個別面板）：
  1. 軌跡 = mv_pairs_color.json 的跨畫面對應用 union-find 連起來（索引對應 FINAL_submission_fg_col0.5t_gadq.json 的物件）
  2. 目前最終檔彩色 hotspot 在軌跡內的分布；每條軌跡內依分數排 主要（最高）/ 次要
  3. 次要 vs 主要 vs 全部選片中，已知假 / 已知真的比例；另看「離影像中心最近的那個視角」是否較常是已知真
用法：python track_screen.py
"""
import json, os
import numpy as np
import cv2
import screen
from fs_eval import color_hot, CODEX
from pdg_blend import rank01
from mv_consensus import groups_from

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OLD = os.path.join(ROOT, "FINAL_submission_fg_col0.5t_gadq.json")
CUR = os.path.join(ROOT, "FINAL_submission_IRsp3.json")


def center(o):
    p = np.asarray(o["points"], np.float32)
    return cv2.minAreaRect(p)[0]


def main():
    C = screen._load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    by = {}
    for k, j in keys:
        by.setdefault(k, []).append(j)
    old = json.load(open(OLD, encoding="utf-8")); cur = json.load(open(CUR, encoding="utf-8"))
    pairs = json.load(open(os.path.join(HERE, "mv_pairs_color.json")))
    ck = sorted({p["a"] for p in pairs} | {p["b"] for p in pairs})
    same = sum(len(old[k]) == len(cur[k]) for k in ck)
    print("彩色有對齊的圖 %d 張；物件數和舊檔相同 %d 張" % (len(ck), same))
    # 目前最終檔的彩色 hotspot（preds 鍵 (k, j)），以及舊檔物件索引 ↔ preds 鍵
    hot_cur, kj2cur = color_hot(cur, d, sel, by)
    _, kj2old = color_hot(old, d, sel, by)
    old2kj = {v: k for k, v in kj2old.items()}
    sets = {"lf/lt": (C["lf"], C["lt"])}
    for name, path in CODEX.items():
        X, _ = color_hot(json.load(open(path, encoding="utf-8")), d, sel, by)
        prev, _ = color_hot(json.load(open(os.path.join(ROOT, "FINAL_submission_fg_strip_or_dense_trk.json"), encoding="utf-8")), d, sel, by)
        sets[name] = (X - prev, prev - X)
    KF = set().union(*[f for f, _ in sets.values()]); KT = set().union(*[t for _, t in sets.values()])
    sc_all = 0.75 * rank01(np.array([sel[k][j]["mix"] for k, j in keys])) + 0.25 * rank01(np.array([d[k][j]["hot_pdg"] for k, j in keys]))
    sc = {kj: float(v) for kj, v in zip(keys, sc_all)}
    links = [(old2kj[(p["a"], i)], old2kj[(p["b"], j)]) for p in pairs for i, j in p["corr"]
             if (p["a"], i) in old2kj and (p["b"], j) in old2kj]
    groups = [g for g in groups_from(links) if len(g) <= 12]
    in_track = {x: n for n, g in enumerate(groups) for x in g}
    print("軌跡 %d 條（2～12 個視角），涵蓋 %d 片；目前彩色 hotspot %d 片，其中在軌跡內 %d 片" % (
        len(groups), len(in_track), len(hot_cur), sum(x in in_track for x in hot_cur)))
    cnt = np.bincount([sum(x in hot_cur for x in g) for g in groups])
    print("每條軌跡被選的次數分布（0,1,2,...）：%s" % cnt.tolist())
    prim, seco, single = set(), set(), set()
    for g in groups:
        h = sorted([x for x in g if x in hot_cur], key=lambda x: -sc[x])
        if len(h) == 1:
            single.add(h[0])
        elif len(h) >= 2:
            prim.add(h[0]); seco.update(h[1:])
    outside = {x for x in hot_cur if x not in in_track}

    def rate(S_, name):
        f, t = len(S_ & KF), len(S_ & KT)
        print("  %-26s %4d 片：已知假 %3d（%.1f%%）、已知真 %3d（%.1f%%）" % (name, len(S_), f, 100 * f / max(len(S_), 1), t, 100 * t / max(len(S_), 1)))
    print("已知假 %d、已知真 %d（各組 %s）" % (len(KF), len(KT), {n: (len(a), len(b)) for n, (a, b) in sets.items()}))
    rate(hot_cur, "全部彩色選片")
    rate(outside, "不在軌跡內")
    rate(single, "軌跡內只被選 1 次")
    rate(prim, "軌跡內多次：分數最高那次")
    rate(seco, "軌跡內多次：其他（次要）")
    # 未被選、但同軌跡有選片的面板（若標註者只標一部分視角，這些應偏「真的不是」）
    mates = {x for g in groups if any(y in hot_cur for y in g) for x in g if x not in hot_cur}
    rate(mates, "同軌跡有選片、自己沒被選")
    # 視角位置：被選的視角是否是軌跡中最靠影像中心 / 面板最大的
    print("位置：軌跡內多次被選的選片，依「離影像中心距離」排名（1 = 最中心）")
    for name, S_ in (("已知真", (prim | seco) & KT), ("已知假", (prim | seco) & KF), ("全部", prim | seco)):
        rk = []
        for x in S_:
            g = groups[in_track[x]]
            dist = []
            for y in g:
                k, j = y
                o = sel[k][j]
                c = center(o); dist.append(np.hypot(c[0] - 320, c[1] - 256))
            rk.append(1 + sorted(dist).index(dist[g.index(x)]))
        if rk:
            print("  %-6s %3d 片：平均名次 %.2f（軌跡平均大小 %.1f），名次 1 的比例 %.0f%%" % (
                name, len(rk), np.mean(rk), np.mean([len(groups[in_track[x]]) for x in S_]), 100 * np.mean(np.array(rk) == 1)))


if __name__ == "__main__":
    main()
