# -*- coding: utf-8 -*-
"""灰階 IR 外框修補的探針（10/29）：問題圖用不同 IR 模型 / 解析度 / 切塊重新偵測，和最終檔外框並排比較。
用法：python ir_fix_probe.py run=IR_all_1024 imgsz=1280 tiles=2 imgs=test_537,test_556,test_550,test_358
輸出 tools/ir_probe_<run>_<imgsz>_t<tiles>.jpg（每列：最終檔外框 | 新偵測），並印出每張的面板數與面積異常數。
"""
import json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon
import geo_eo

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def stats(polys):
    A = np.array([Polygon(p).buffer(0).area for p in polys if len(p) >= 3])
    if not len(A):
        return 0, 0, 0
    med = np.median(A)
    return len(A), int((A > 1.7 * med).sum()), int((A < 0.55 * med).sum())


def main(run, imgsz, tiles, names):
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_strip_or_dense_trk_cf552.json"), encoding="utf-8"))
    kp = [("test/IR/image/%s.jpg" % n, os.path.join(ROOT, "9_30_test_set", "test", "IR", "image", n + ".jpg")) for n in names]
    new = geo_eo.predict_hulls_tiled(run, kp, conf=0.5, tiles=tiles, imgsz_full=imgsz)
    rows = []
    for k, path in kp:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        old = [o["points"] for o in S[k] if o["label"] in ("solar_panel", "hotspot")]
        nw = [p.tolist() if hasattr(p, "tolist") else p for p in new.get(k, [])]
        print("%s 最終檔 %s（面板, 過大, 過小）→ 新 %s" % (k[-12:-4], stats(old), stats(nw)))
        a, b = img.copy(), img.copy()
        for p in old:
            cv2.polylines(a, [np.array(p, np.int32)], True, (0, 255, 0), 1)
        for p in nw:
            cv2.polylines(b, [np.array(p, np.int32)], True, (0, 200, 255), 1)
        # 只顯示有面板的區域並放大
        P = np.vstack([np.array(p) for p in old + nw]); x0, y0 = np.maximum(P.min(0).astype(int) - 10, 0); x1, y1 = P.max(0).astype(int) + 10
        crop = lambda im: cv2.resize(im[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        rows.append(np.hstack([crop(a), crop(b)]))
    W = max(r.shape[1] for r in rows)
    out = np.vstack([np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows])
    cv2.imencode(".jpg", out)[1].tofile(os.path.join(HERE, "tools", "ir_probe_%s_%d_t%d.jpg" % (run, imgsz, tiles)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("run", "IR_all_1024"), int(o.get("imgsz", 1280)), int(o.get("tiles", 2)),
         o.get("imgs", "test_537,test_556,test_550,test_358").split(","))
