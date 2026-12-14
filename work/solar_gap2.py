# -*- coding: utf-8 -*-
"""solar_panel 損失拆解（11/14 版，接續 10/29 solar_gap.py）：用「現在」的正式流程
（poly_v2 → 前景裁切 → 刪殘骸 → 合併 → 重疊整理 → 三尺寸四角模型平均）在 104 張留出驗證圖上，
把 solar 外框損失分成：幾何（配對到的框不準）、誤報（s = 0 / 重複）、漏抓（GT 沒有任何預測交到），
再看幾何損失集中在哪裡：貼影像邊的面板、IoU 尾巴、場地。只讀不寫（除了 log）。
用法：python solar_gap2.py [mods=EO,IR] [tags=_sp,_s192sp,_s256sp]
"""
import os, sys, pickle, collections, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import quad_refine as Q
from geom_fg_refine_val import poly_v2, THR, load_gt
from build_fg_refined_submission import short_side
import official_metric as M
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
from ovfix_val import fg
from solar_gap import parts, f1


def main(mods=("EO", "IR"), tags=("_sp", "_s192sp", "_s256sp")):
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.groups()
    for mod in mods:
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        nets = [Q.load_net(mod, t) for t in tags]
        acc = collections.defaultdict(lambda: np.zeros(4))
        loss = collections.defaultdict(lambda: np.zeros(3))   # bucket -> [Σ(1-r) 召回損失, GT 數, Σ IoU]
        cnt = collections.defaultdict(collections.Counter)
        worst = []
        for (m, i), objs in sorted(raw.items()):
            if m != mod:
                continue
            o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
            o0 = [o for o in o0 if o["points"]]
            img = Q.imread(os.path.join(Q.TRAIN, mod, "image", i + ".jpg"))
            f = fg(img, o0, mod); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
            f, _ = merge_image(f, W, H); f, _ = fix_image(f)
            kind = "EO" if mod == "EO" else ("IR_dense" if short_side(o0) < 40 else "IR_close")
            base = [o["points"] for o in f]
            refs = [Q.refine(n, img, base, iters=1) for n in nets]
            pol = [(sum(r[k] for r in refs) / len(refs)).tolist() for k in range(len(base))]
            P = [M.to_poly(p) for p in pol]
            Graw = load_gt(mod, i); G = [M.to_poly(g) for g in Graw]
            rg, sp, I = parts(P, G)
            nG, nP = len(G), len(P)
            R, S = sum(r for r, _ in rg), sum(s for s, _, k in sp if k)
            g_ = "grp_" + grp.get(i, "?")
            for kk in (kind, "ALL"):
                acc[(kk, "actual")] += [R, S, nG, nP]
            P2 = list(P)
            for ii, (s, j, k) in enumerate(sp):
                if k:
                    P2[ii] = G[j]
            rg2, sp2, _ = parts(P2, G)
            P3 = [p for ii, p in enumerate(P) if sp[ii][2] and sp[ii][0] > 0]
            rg3, sp3, _ = parts(P3, G)
            miss = [G[j] for j, (r, bi) in enumerate(rg) if bi < 0]
            rg4, sp4, _ = parts(P + miss, G)
            for kk in (kind, "ALL"):
                acc[(kk, "geom")] += [sum(r for r, _ in rg2), sum(s for s, _, k in sp2 if k), nG, nP]
                acc[(kk, "noFP")] += [sum(r for r, _ in rg3), sum(s for s, _, k in sp3 if k), nG, len(P3)]
                acc[(kk, "addMiss")] += [sum(r for r, _ in rg4), sum(s for s, _, k in sp4 if k), nG, nP + len(miss)]
            # 每個 GT 的召回損失，依「貼影像邊」「IoU 區間」「場地」分桶
            for j, (r, bi) in enumerate(rg):
                xs = [p[0] for p in Graw[j]]; ys = [p[1] for p in Graw[j]]
                edge = min(xs) <= 3 or min(ys) <= 3 or max(xs) >= W - 4 or max(ys) >= H - 4
                iou = M.iou_from(P[bi], G[j], I[bi][j]) if bi >= 0 else 0.0
                b = "miss" if bi < 0 else ("<0.80" if iou < 0.8 else "0.80-0.90" if iou < 0.9 else "0.90-0.95" if iou < 0.95 else ">=0.95")
                for key in ((kind, "edge" if edge else "inner"), (kind, "iou " + b), (kind, g_)):
                    loss[key] += [1 - r, 1, iou]
                if bi >= 0 and iou < 0.8:
                    worst.append((round(iou, 3), mod, i, j, edge))
            cnt[kind]["fp"] += sum(1 for s, j, k in sp if j < 0)
            cnt[kind]["dup"] += sum(1 for s, j, k in sp if j >= 0 and not k)
            cnt[kind]["miss"] += len(miss); cnt[kind]["gt"] += nG; cnt[kind]["pred"] += nP; cnt[kind]["img"] += 1
        print("=" * 20, mod, "tags", "+".join(tags))
        for kk in sorted({k for k, _ in acc}):
            b0 = f1(*acc[(kk, "actual")])
            print("%-8s F1 %.4f | 幾何完美 +%.4f | 刪誤報 +%.4f | 補漏抓 +%.4f | %s" % (
                kk, b0, f1(*acc[(kk, "geom")]) - b0, f1(*acc[(kk, "noFP")]) - b0, f1(*acc[(kk, "addMiss")]) - b0,
                dict(cnt[kk]) if kk != "ALL" else ""))
        tot = collections.defaultdict(float)
        for (kind, b), v in loss.items():
            if b in ("edge", "inner"):
                tot[kind] += v[0]
        for (kind, b), v in sorted(loss.items()):
            print("   %-8s %-12s GT %5d  召回損失 %.1f（占該類 %.1f%%）平均 1-r %.4f  平均 IoU %.4f" % (
                kind, b, v[1], v[0], 100 * v[0] / max(tot[kind], 1e-9), v[0] / max(v[1], 1), v[2] / max(v[1], 1)))
        worst.sort()
        print("   IoU < 0.8 的配對 %d 個，最差 15：%s" % (len(worst), worst[:15]))
        json.dump(worst, open(os.path.join(HERE, "solar_gap2_worst_%s.json" % mod), "w"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(tuple(o.get("mods", "EO,IR").split(",")), tuple(o.get("tags", "_sp,_s192sp,_s256sp").split(",")))
