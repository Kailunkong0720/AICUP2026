# -*- coding: utf-8 -*-
"""重複框刪除規則的驗證（10/29）：104 張留出驗證圖（Codex 快取 D:\\codextaiyang\\cache\\geom_val_raw.pkl，
runs/IR、runs/EO 預測，沒看過驗證圖；外框照正式流程 poly_v2、信心門檻同正式）。
規則（同類別兩框）：小框 ≥ 70% 落在大框內、且大框面積在同圖面板中位數 0.7～1.4 倍 → 刪小框。
另測：碎片（< 中位數 0.25 倍、不貼邊）刪除。比較官方 solar_panel 類 TIoU（面板 / 異常標籤合併，只看外框）。
用法：python dedup_val.py
"""
import os, sys, pickle, json
import numpy as np
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from geom_fg_refine_val import poly_v2, THR, load_gt
import official_metric as M


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def dedup(polys, frag=False, W=None, H=None):
    Q = [P(p) for p in polys]; A = np.array([q.area for q in Q]); med = float(np.median(A)) if len(A) else 0
    drop = set()
    for i in range(len(Q)):
        for j in range(len(Q)):
            if i == j or i in drop or j in drop:
                continue
            big, small = (i, j) if A[i] >= A[j] else (j, i)
            if small == i and A[i] == A[j]:
                continue
            inter = Q[i].intersection(Q[j]).area
            if inter >= 0.7 * A[small] and 0.7 * med <= A[big] <= 1.4 * med:
                drop.add(small)
    if frag:
        for i, q in enumerate(Q):
            xy = np.asarray(q.exterior.coords) if q.geom_type == "Polygon" else np.zeros((1, 2))
            border = xy[:, 0].min() <= 3 or xy[:, 1].min() <= 3 or xy[:, 0].max() >= W - 4 or xy[:, 1].max() >= H - 4
            if med and A[i] < 0.25 * med and not border:
                drop.add(i)
    return [p for i, p in enumerate(polys) if i not in drop], len(drop)


def score(preds_by_img, gts_by_img):
    R = S = nG = nP = 0
    for k in gts_by_img:
        Pp = [M.to_poly(p) for p in preds_by_img[k]]; G = [M.to_poly(g) for g in gts_by_img[k]]
        r, s = M.tiou_image(Pp, G); R += r; S += s; nG += len(G); nP += len(Pp)
    Rc, Pc = R / nG, S / nP
    return 2 * Rc * Pc / (Rc + Pc)


def main():
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    for mod, (W, H) in (("EO", (1920, 1080)), ("IR", (640, 512))):
        base, dd, ddf, gts, nd, ndf = {}, {}, {}, {}, 0, 0
        for (m, i), objs in raw.items():
            if m != mod:
                continue
            polys = [poly_v2(o["xy"], mod) for o in objs if o["conf"] >= THR[o["label"]]]
            polys = [p for p in polys if p]
            base[i] = polys
            dd[i], a = dedup(polys); nd += a
            ddf[i], b = dedup(polys, frag=True, W=W, H=H); ndf += b
            gts[i] = load_gt(mod, i)
        print("%s：%d 張；原始 %.5f → 刪重複（%d 個）%.5f → 再刪碎片（共 %d 個）%.5f" % (
            mod, len(base), score(base, gts), nd, score(dd, gts), ndf, score(ddf, gts)))


if __name__ == "__main__":
    main()
