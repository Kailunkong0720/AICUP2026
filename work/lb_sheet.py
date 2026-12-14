# -*- coding: utf-8 -*-
"""把排行榜反推的「已知真」/「已知假」彩色面板排成對照圖，觀察比賽彩色 hotspot 的標註規律（只用來理解，不逐片挑選）。
每格 = 面板外接矩形往外擴 60%（看得到鄰居），綠框 = 該面板。
用法：python lb_sheet.py [n=24] [seed=0]   → lb_sheet_true.jpg / lb_sheet_false.jpg（scratch 目錄）
"""
import os, sys, random
import cv2
import numpy as np
from screen import _load
from vlm_hotspot import image_path, read

OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "."


def tile(img, poly, size=200, pad=0.6):
    p = np.asarray(poly, np.float32)
    x0, y0 = p.min(0); x1, y1 = p.max(0)
    w, h = x1 - x0, y1 - y0
    s = max(w, h) * (1 + pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0, Y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    X1, Y1 = int(min(img.shape[1], cx + s / 2)), int(min(img.shape[0], cy + s / 2))
    c = img[Y0:Y1, X0:X1].copy()
    cv2.polylines(c, [(p - [X0, Y0]).astype(np.int32)], True, (0, 255, 0), 1)
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_NEAREST)


def sheet(items, d, name, n, cols=6):
    tiles = []
    for k, j in items[:n]:
        t = tile(read(image_path(k)), d[k][j]["points"])
        cv2.putText(t, "%s/%d" % (k.split("/")[-1][:9], j), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(os.path.join(OUT, name), np.vstack(rows))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    n, seed = int(o.get("n", 24)), int(o.get("seed", 0))
    C = _load()
    for nm, S in (("lb_sheet_true.jpg", C["lt"]), ("lb_sheet_false.jpg", C["lf"])):
        items = sorted(S); random.Random(seed).shuffle(items)
        sheet(items, C["d"], nm, n)
    print("ok")
