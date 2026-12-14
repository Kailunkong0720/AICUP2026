# -*- coding: utf-8 -*-
"""11/14：沒看過的場地（IR G02，用 _spxG02）掉的分數有多少是「整個場地一致的大小 / 位置偏差」？
掃全域 sx, sy（以每片中心縮放）與 dx, dy，看最佳全域校正能把 .927 拉回多少（看過時 .9735）。
如果大部分是全域偏差 → 新場地的損失主要靠「每場地校準」（彩色已用排行榜做過；EO 沒做過）。
用法：python unseen_bias.py [tag=_spxG02] [grp=G02]
"""
import collections, itertools, os, pickle, sys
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
from grid_smooth import f1


def xform(p, sx, sy, dx, dy):
    p = np.asarray(p, float); c = p.mean(0)
    return np.stack([c[0] + (p[:, 0] - c[0]) * sx + dx, c[1] + (p[:, 1] - c[1]) * sy + dy], 1).tolist()


def main(tag, gsel, mod="IR"):
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.groups(); net = Q.load_net(mod, tag)
    items = []
    for (m, i), objs in sorted(raw.items()):
        if m != mod or grp.get(i) != gsel:
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        img = Q.imread(os.path.join(Q.TRAIN, mod, "image", i + ".jpg"))
        f = fg(img, o0, mod); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, *((1920, 1080) if mod == "EO" else (640, 512))); f, _ = fix_image(f)
        ref = [r.tolist() for r in Q.refine(net, img, [o["points"] for o in f], iters=1)]
        items.append((ref, [M.to_poly(x) for x in load_gt(mod, i)]))
    print("%s 影像 %d 張、%s" % (gsel, len(items), tag))

    def score(sx, sy, dx, dy):
        a = np.zeros(4)
        for ref, G in items:
            P = [M.to_poly(xform(p, sx, sy, dx, dy)) for p in ref]
            r, s = M.tiou_image(P, G); a += [r, s, len(G), len(P)]
        return f1(a)
    s0 = score(1, 1, 0, 0); print("不校正 %.4f" % s0)
    best = (s0, 1, 1, 0, 0)
    for sx, sy in itertools.product((0.96, 0.98, 1.0, 1.02, 1.04), repeat=2):
        v = score(sx, sy, 0, 0)
        if v > best[0]: best = (v, sx, sy, 0, 0)
    print("最佳縮放 %.4f sx %.2f sy %.2f" % best[:3])
    _, sx, sy, _, _ = best
    for dx, dy in itertools.product((-0.6, -0.3, 0, 0.3, 0.6), repeat=2):
        v = score(sx, sy, dx, dy)
        if v > best[0]: best = (v, sx, sy, dx, dy)
    print("再加平移 %.4f sx %.2f sy %.2f dx %+.1f dy %+.1f" % best)
    v, sx, sy, dx, dy = best
    for sx2, sy2 in itertools.product((sx - .01, sx, sx + .01), (sy - .01, sy, sy + .01)):
        w = score(sx2, sy2, dx, dy)
        if w > best[0]: best = (w, sx2, sy2, dx, dy)
    print("細調 %.4f sx %.2f sy %.2f dx %+.1f dy %+.1f（全域校正可拿回 %+.4f）" % (best + (best[0] - s0,)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("tag", "_spxG02"), o.get("grp", "G02"), o.get("mod", "IR"))
