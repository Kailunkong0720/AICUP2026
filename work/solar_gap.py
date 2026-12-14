# -*- coding: utf-8 -*-
"""solar_panel 外框分數的損失拆解（10/29）：104 張留出驗證圖、正式流程（poly_v2 → 前景裁切 → 刪殘骸 → 合併 → 重疊整理）。
把損失分成三塊，各自換成「完美」後看 F1 上升多少：
  幾何：配對到的預測換成它的 GT 外框
  誤報：s = 0 的預測（對不到 GT 或重複）刪掉
  漏抓：沒有任何預測交到的 GT 補上
另外列出配對 IoU 分布（依影像類型：EO / IR 近拍 / IR 密集）。
用法：python solar_gap.py
"""
import os, sys, pickle, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from geom_fg_refine_val import poly_v2, THR, load_gt, imread
from build_fg_refined_submission import short_side
import official_metric as M
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
from ovfix_val import fg


def parts(P, G):
    """回傳每個 GT 的 (r, 最佳預測 i)，每個預測的 (s, 指派 GT j, 是否保留)。"""
    I = [[M.inter_area(p, g) for g in G] for p in P]
    rg = []
    for j, g in enumerate(G):
        bi, b = -1, 0.0
        for i in range(len(P)):
            if I[i][j] > b:
                b, bi = I[i][j], i
        rg.append((M.iou_from(P[bi], g, b) * b / g.area if bi >= 0 and g.area > 0 else 0.0, bi))
    sp = []
    for i, p in enumerate(P):
        bj, b = -1, 0.0
        for j in range(len(G)):
            if I[i][j] > b:
                b, bj = I[i][j], j
        if bj < 0:
            sp.append([0.0, -1, False]); continue
        others = [G[j] for j in range(len(G)) if j != bj and I[i][j] > 0]
        o = 0.0
        if others:
            from shapely.ops import unary_union
            o = p.intersection(unary_union(others)).difference(G[bj]).area / p.area
        sp.append([M.iou_from(p, G[bj], b) * (1 - o), bj, False])
    keep = {}
    for i, (s, j, _) in enumerate(sp):
        if j >= 0 and (j not in keep or s > sp[keep[j]][0]):
            keep[j] = i
    for j, i in keep.items():
        sp[i][2] = True
    return rg, sp, I


def f1(R, S, nG, nP):
    r, p = R / max(nG, 1), S / max(nP, 1)
    return 2 * r * p / max(r + p, 1e-9)


def main():
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    for mod, (W, H) in (("EO", (1920, 1080)), ("IR", (640, 512))):
        acc = collections.defaultdict(lambda: np.zeros(4))   # kind/variant -> R S nG nP
        ious = collections.defaultdict(list); cnt = collections.defaultdict(collections.Counter)
        for (m, i), objs in sorted(raw.items()):
            if m != mod:
                continue
            o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
            o0 = [o for o in o0 if o["points"]]
            img = imread(os.path.join(ROOT, "9_16_train_set", "train", mod, "image", i + ".jpg"))
            f = fg(img, o0, mod)
            d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
            f, _ = merge_image(f, W, H); f, _ = fix_image(f)
            kind = "EO" if mod == "EO" else ("IR_dense" if short_side(o0) < 40 else "IR_close")
            P = [M.to_poly(o["points"]) for o in f]; G = [M.to_poly(g) for g in load_gt(mod, i)]
            rg, sp, I = parts(P, G)
            nG, nP = len(G), len(P)
            R, S = sum(r for r, _ in rg), sum(s for s, _, k in sp if k)
            for kk in (kind, "ALL"):
                acc[(kk, "actual")] += [R, S, nG, nP]
            # 幾何完美：保留的預測換成 GT
            P2 = list(P)
            for ii, (s, j, k) in enumerate(sp):
                if k:
                    P2[ii] = G[j]
            rg2, sp2, _ = parts(P2, G)
            for kk in (kind, "ALL"):
                acc[(kk, "geom")] += [sum(r for r, _ in rg2), sum(s for s, _, k in sp2 if k), nG, nP]
            # 誤報刪除
            P3 = [p for ii, p in enumerate(P) if sp[ii][2] and sp[ii][0] > 0]
            rg3, sp3, _ = parts(P3, G)
            for kk in (kind, "ALL"):
                acc[(kk, "noFP")] += [sum(r for r, _ in rg3), sum(s for s, _, k in sp3 if k), nG, len(P3)]
            # 漏抓補上
            miss = [G[j] for j, (r, bi) in enumerate(rg) if bi < 0]
            P4 = P + miss
            rg4, sp4, _ = parts(P4, G)
            for kk in (kind, "ALL"):
                acc[(kk, "addMiss")] += [sum(r for r, _ in rg4), sum(s for s, _, k in sp4 if k), nG, len(P4)]
            # 統計
            for ii, (s, j, k) in enumerate(sp):
                if k:
                    ious[kind].append(M.iou_from(P[ii], G[j], I[ii][j]))
                elif j < 0:
                    cnt[kind]["fp_nomatch"] += 1
                else:
                    cnt[kind]["dup"] += 1
            cnt[kind]["miss"] += len(miss); cnt[kind]["gt"] += nG; cnt[kind]["pred"] += nP; cnt[kind]["img"] += 1
            cnt[kind]["gt_pts4"] += sum(1 for g in load_gt(mod, i) if len(g) == 4)
        for kk in sorted({k for k, _ in acc}):
            base = f1(*acc[(kk, "actual")])
            print("%s %-8s F1 %.4f | 幾何完美 +%.4f | 刪誤報 +%.4f | 補漏抓 +%.4f" % (
                mod, kk, base, f1(*acc[(kk, "geom")]) - base, f1(*acc[(kk, "noFP")]) - base, f1(*acc[(kk, "addMiss")]) - base))
        for kk, v in ious.items():
            v = np.array(v)
            print("   %s IoU 平均 %.4f 中位 %.4f；<0.8 %.1f%%、<0.9 %.1f%%；%s" % (kk, v.mean(), np.median(v), 100 * (v < 0.8).mean(),
                  100 * (v < 0.9).mean(), dict(cnt[kk])))


if __name__ == "__main__":
    main()
