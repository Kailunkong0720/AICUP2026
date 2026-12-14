# -*- coding: utf-8 -*-
"""過夜候選和目前最終檔的比較（11/7）：格式、只動彩色、尺寸差、代理指標、差最多的影像。
用法：python color_compare.py base=FINAL_submission_colqS3H48.json files=a.json,b.json [draw=a.json] [n=6] [out=資料夾]
"""
import hashlib, json, math, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from build_fg_refined_submission import is_color, imread, poly
from edge_snap import order, SIDE
from night_summary import spread


def size(pts):
    Q = np.array(order(pts), dtype=float)
    return (np.linalg.norm(Q[1] - Q[0]) + np.linalg.norm(Q[2] - Q[3])) / 2, (np.linalg.norm(Q[3] - Q[0]) + np.linalg.norm(Q[2] - Q[1])) / 2


def main(base, files, draw, n, out):
    F = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    color = {k for k in F if "/IR/" in k and F[k] and is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))))}
    keys = sorted(color)
    imgs = {k: imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))).max(2).astype(np.float32) for k in keys}
    q0, t0, m0 = spread(F, keys, imgs)
    print("%s｜代理 %.3f（%s）" % (base, t0, " ".join("%s %.3f" % (s, q0[s]) for s in SIDE)), flush=True)
    for f in files:
        S = json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
        bad = []
        if set(S) != set(F):
            bad.append("影像集合不同")
        other = sum(S[k] != F[k] for k in F if k not in color)
        if other:
            bad.append("非彩色影像變動 %d 張" % other)
        ious, dw, dh, dx, dy, per = [], [], [], [], [], {}
        for k in keys:
            if len(S[k]) != len(F[k]):
                bad.append("%s 片數不同" % k); continue
            v = []
            for a, b in zip(F[k], S[k]):
                if a.get("label") != b.get("label") or a.get("reason") != b.get("reason"):
                    bad.append("%s 類別或文字不同" % k)
                if not (len(b["points"]) >= 3 and all(math.isfinite(c) for p in b["points"] for c in p) and all(0 <= p[0] <= 640 and 0 <= p[1] <= 512 for p in b["points"])):
                    bad.append("%s 座標不合法" % k)
                P, Q = poly(a["points"]), poly(b["points"])
                if not Q.is_valid or Q.area <= 0:
                    bad.append("%s 多邊形無效" % k); continue
                i = P.intersection(Q).area
                iou = i / (P.area + Q.area - i + 1e-9)
                ious.append(iou); v.append(iou)
                wa, ha = size(a["points"]); wb, hb = size(b["points"])
                dw.append(wb - wa); dh.append(hb - ha); dx.append(Q.centroid.x - P.centroid.x); dy.append(Q.centroid.y - P.centroid.y)
            per[k] = float(np.mean(v)) if v else 1.0
        q, t, m = spread(S, keys, imgs)
        print("%-34s %s｜IoU %.4f（最低 5%% %.4f）dw %+.3f dh %+.3f dx %+.3f dy %+.3f｜代理 %.3f（%s）｜%s" % (
            f, hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest().upper()[:16], np.mean(ious), np.percentile(ious, 5), np.median(dw), np.median(dh), np.median(dx), np.median(dy), t,
            " ".join("%s %.3f" % (s, q[s]) for s in SIDE), "格式 OK" if not bad else "問題 %d：%s" % (len(bad), bad[:3])), flush=True)
        if f == draw:
            worst = sorted(per, key=per.get)[:n]
            print("差最多的影像：", [(k.split("/")[-1], round(per[k], 3)) for k in worst], flush=True)
            for k in worst + [x for x in keys if x.endswith("test_384.jpg")]:
                I = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
                big = cv2.resize(I, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                for src, c in ((F, (0, 0, 255)), (S, (0, 255, 0))):
                    for o in src[k]:
                        cv2.polylines(big, [np.round(np.array(o["points"]) * 3 + 1).astype(np.int32)], True, c, 1, cv2.LINE_AA)
                cv2.imwrite(os.path.join(out, "cmp_%s.png" % os.path.basename(k)[:-4]), big)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_colqS3H48.json"), o["files"].split(","), o.get("draw"), int(o.get("n", 6)), o.get("out", HERE))
