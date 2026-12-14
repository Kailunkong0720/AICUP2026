# -*- coding: utf-8 -*-
"""外框超出影像範圍的處理（11/7）。最終檔有約 3,400 片的角點落在影像外（模型預測，例如 y = −0.32）。
GT 通常不超出影像，所以裁回影像範圍可能有小增益。留出圖真實 GT：比較裁切前後的 TIoU，也統計 GT 本身是否超出。
用法：python clip_val.py   → work/clip_val.txt
"""
import collections, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import quad_refine as Q
import official_metric as M
from geom_fg_refine_val import poly_v2, THR, load_gt
from build_fg_refined_submission import short_side
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
from ovfix_val import fg


def main():
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    lines = []
    for mod, spec, (W, H) in (("EO", ",_s192,_s256", (1920, 1080)), ("IR", ",_s192", (640, 512))):
        nets = Q.load_groups(mod, spec)
        state = collections.defaultdict(list); out_pred = collections.Counter(); out_gt = collections.Counter(); n_gt = collections.Counter(); n_pred = collections.Counter()
        for (m, i), objs in sorted(raw.items()):
            if m != mod:
                continue
            o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
            o0 = [o for o in o0 if o["points"]]
            if not o0:
                continue
            img = Q.imread(os.path.join(Q.TRAIN, mod, "image", i + ".jpg"))
            f = fg(img, o0, mod); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
            f, _ = merge_image(f, W, H); f, _ = fix_image(f)
            ref = Q.refine_groups(nets, img, [np.asarray(o["points"], float) for o in f])
            Gxy = load_gt(mod, i)
            kind = "EO" if mod == "EO" else ("dense" if short_side(o0) < 40 else "close")
            state[kind].append((ref, [M.to_poly(x) for x in Gxy]))
            for r in ref:
                n_pred[kind] += 1; out_pred[kind] += bool((r[:, 0] < 0).any() or (r[:, 1] < 0).any() or (r[:, 0] > W).any() or (r[:, 1] > H).any())
            for g in Gxy:
                a = np.asarray(g, float); n_gt[kind] += 1; out_gt[kind] += bool((a[:, 0] < 0).any() or (a[:, 1] < 0).any() or (a[:, 0] > W).any() or (a[:, 1] > H).any())

        def F(items, clip):
            acc = np.zeros(4)
            for ref, G in items:
                P_ = [M.to_poly((np.c_[np.clip(r[:, 0], 0, W), np.clip(r[:, 1], 0, H)] if clip else r).tolist()) for r in ref]
                x, s = M.tiou_image(P_, G); acc += [x, s, len(G), len(P_)]
            return 2 * (acc[0] / acc[2]) * (acc[1] / acc[3]) / (acc[0] / acc[2] + acc[1] / acc[3])
        for kind, items in state.items():
            s = "%s %d 張：預測超出 %d / %d 片、GT 超出 %d / %d 片；TIoU 不裁 %.5f、裁到影像內 %.5f" % (kind, len(items), out_pred[kind], n_pred[kind], out_gt[kind], n_gt[kind], F(items, False), F(items, True))
            print(s, flush=True); lines.append(s)
    open(os.path.join(HERE, "clip_val.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
