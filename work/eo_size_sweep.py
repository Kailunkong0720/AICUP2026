# -*- coding: utf-8 -*-
"""EO 外框尺寸掃描（11/7）。彩色外框加高、加寬在排行榜上都有效，EO 只掃過平移、沒有掃過尺寸。
留出圖真實 GT：修正後外框的寬高偏差，以及改寬高時 TIoU 的變化；crack 另外統計。只讀快取和權重，不改任何繳交檔。
用法：python eo_size_sweep.py    → work/eo_size_sweep.txt
"""
import collections, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import quad_refine as Q
import official_metric as M
from geom_fg_refine_val import poly_v2, THR, load_gt
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
from ovfix_val import fg
from edge_bias import shift_edges

GRID = [(0, 0)] + [(d, 0) for d in (-.2, -.1, .1, .2)] + [(0, d) for d in (-.2, -.1, .1, .2)] + [(.1, .1), (-.1, -.1)]
OUT = os.path.join(HERE, "eo_size_sweep.txt")


def wh(p):
    p = np.asarray(p, float)
    return p[:, 0].max() - p[:, 0].min(), p[:, 1].max() - p[:, 1].min()


def main():
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    nets = Q.load_groups("EO", ",_s192,_s256")
    state = []; dW = []; dH = []; size = []
    for (m, i), objs in sorted(raw.items()):
        if m != "EO":
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "EO")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        if not o0:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "EO", "image", i + ".jpg"))
        f = fg(img, o0, "EO"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, 1920, 1080); f, _ = fix_image(f)
        ref = Q.refine_groups(nets, img, [np.asarray(o["points"], float) for o in f])
        Gxy = load_gt("EO", i); G = [M.to_poly(x) for x in Gxy]
        state.append(([r.tolist() for r in ref], G))
        C = np.array([[g.centroid.x, g.centroid.y] for g in G]) if G else np.zeros((0, 2))
        for r in ref:
            q = M.to_poly(r.tolist())
            if q.area <= 0 or not len(C):
                continue
            j = int(np.argmin(np.linalg.norm(C - [q.centroid.x, q.centroid.y], axis=1))); g = G[j]
            x = q.intersection(g).area
            if x / (q.area + g.area - x + 1e-9) >= .7:
                wg, hg = wh(Gxy[j]); wr, hr = wh(r)
                dW.append(wg - wr); dH.append(hg - hr); size.append((wr, hr))

    def F(dw, dh):
        acc = np.zeros(4)
        for ref, G in state:
            P_ = [M.to_poly(shift_edges(r, -dw / 2, dw / 2, -dh / 2, dh / 2)) for r in ref]
            x, s = M.tiou_image(P_, G); acc += [x, s, len(G), len(P_)]
        return 2 * (acc[0] / acc[2]) * (acc[1] / acc[3]) / (acc[0] / acc[2] + acc[1] / acc[3])
    s = np.array(size); lines = []
    lines.append("EO 留出圖 %d 張、%d 片：GT − 修正後 寬 中位 %+.3f 平均 %+.3f；高 中位 %+.3f 平均 %+.3f；框寬中位 %.1f、框高中位 %.1f" % (len(state), len(dW), np.median(dW), np.mean(dW), np.median(dH), np.mean(dH), np.median(s[:, 0]), np.median(s[:, 1])))
    lines.append("TIoU：" + "  ".join("(dw %+.1f, dh %+.1f) %.4f" % (w, h, F(w, h)) for w, h in GRID))
    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
