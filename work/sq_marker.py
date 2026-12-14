# -*- coding: utf-8 -*-
"""12/1 主線：彩色測試 IR 影像上「燒進畫面的小方框」偵測（全自動規則，不指定影像）。
觀察：部分彩色圖的亮斑周圍有約 6–14 px 的深色細框（框內常有小符號）。這裡只做影像處理：
  1. 灰階 → black-hat（3×3 閉運算 − 原圖）抓 1–2 px 寬的深色細線
  2. 連通元件：外接框 5–16 px、近正方形（長寬比 ≤ 1.6）、內部有被包住的亮孔（RETR_CCOMP 有子輪廓）
  3. 只保留落在彩色面板多邊形內的（color_base 的面板）
輸出 work/sq_marker_hits.json：{影像: [[cx, cy, w, h], ...]}；work/sq_marker_scores.json：{影像: {面板序號: 方框數}}
用法：python sq_marker.py [show=test_514,test_069]
"""
import json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def find_squares(img, thr=14.0, sizes=range(7, 14)):
    """環形比對：外框 s×s，四邊（1 px 環，2×2 膨脹容忍 JPEG 模糊）black-hat 平均的最小值 − 框內平均 − 框外一圈平均 ≥ thr。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8)).astype(np.float32)
    bd = cv2.dilate(bh, np.ones((2, 2), np.uint8))
    H, W = g.shape
    Cx = np.pad(np.cumsum(bd, 1), ((0, 0), (1, 0)))
    Cy = np.pad(np.cumsum(bd, 0), ((1, 0), (0, 0)))
    I = cv2.integral(bh)
    cand = []
    for s in sizes:
        ys, xs = np.mgrid[3:H - s - 3, 3:W - s - 3]
        top = (Cx[ys, xs + s] - Cx[ys, xs]) / s
        bot = (Cx[ys + s - 1, xs + s] - Cx[ys + s - 1, xs]) / s
        lef = (Cy[ys + s, xs] - Cy[ys, xs]) / s
        rig = (Cy[ys + s, xs + s - 1] - Cy[ys, xs + s - 1]) / s
        side = np.minimum(np.minimum(top, bot), np.minimum(lef, rig))
        def box(y0, x0, y1, x1):
            return (I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]) / np.maximum((y1 - y0) * (x1 - x0), 1)
        inner = box(ys + 2, xs + 2, ys + s - 2, xs + s - 2)
        # 框外一圈（2 px 寬）的平均：大框 − 原框
        outA = (I[ys + s + 2, xs + s + 2] - I[ys - 2, xs + s + 2] - I[ys + s + 2, xs - 2] + I[ys - 2, xs - 2])
        inA = (I[ys + s, xs + s] - I[ys, xs + s] - I[ys + s, xs] + I[ys, xs])
        outer = (outA - inA) / ((s + 4) ** 2 - s * s)
        # 方框的四條邊是「短線」：邊的延長線（兩端各外推 3 px）不能也是暗線（排除面板間暗縫的轉角）
        e = 3
        ext = np.sort(np.stack([
            (Cx[ys, xs] - Cx[ys, xs - e]) / e, (Cx[ys, xs + s + e] - Cx[ys, xs + s]) / e,
            (Cx[ys + s - 1, xs] - Cx[ys + s - 1, xs - e]) / e, (Cx[ys + s - 1, xs + s + e] - Cx[ys + s - 1, xs + s]) / e,
            (Cy[ys, xs] - Cy[ys - e, xs]) / e, (Cy[ys + s + e, xs] - Cy[ys + s, xs]) / e,
            (Cy[ys, xs + s - 1] - Cy[ys - e, xs + s - 1]) / e, (Cy[ys + s + e, xs + s - 1] - Cy[ys + s, xs + s - 1]) / e]), axis=0)[-3]   # 容許一條邊貼著暗縫（該邊兩端延長線可暗）
        sc = side - np.maximum.reduce([inner, outer, ext])
        for y, x in zip(*np.where(sc >= thr)):
            cand.append((float(sc[y, x]), int(xs[y, x]), int(ys[y, x]), s))
    cand.sort(reverse=True); out = []
    for sc, x, y, s in cand:
        cx, cy = x + s / 2.0, y + s / 2.0
        if all(abs(cx - o[0]) > 6 or abs(cy - o[1]) > 6 for o in out):
            out.append([cx, cy, s, s, round(sc, 1)])
    return out


def main(show="", thr=14.0, out="sq_marker_hits.json"):
    import color_base
    d, keys, sel, by = color_base.load()
    hits, scores = {}, {}
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        sq = find_squares(img, thr=thr)
        res = {}
        for j in by[k]:
            poly = np.asarray(sel[k][j]["points"], np.float32)
            res[str(j)] = sum(cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0 for cx, cy, w, h, _ in sq)
        sq_in = [s for s in sq if any(cv2.pointPolygonTest(np.asarray(sel[k][j]["points"], np.float32), (float(s[0]), float(s[1])), False) >= 0 for j in by[k])]
        hits[k] = sq_in; scores[k] = res
        stem = k.split("/")[-1][:-4]
        if stem in show.split(","):
            v = img.copy()
            for cx, cy, w, h, _ in sq_in:
                cv2.rectangle(v, (int(cx - w / 2) - 3, int(cy - h / 2) - 3), (int(cx + w / 2) + 3, int(cy + h / 2) + 3), (0, 255, 0), 1)
            cv2.imwrite(os.path.join(HERE, "runs", "sq_%s.png" % stem), v)
    json.dump(hits, open(os.path.join(HERE, out), "w"))
    json.dump(scores, open(os.path.join(HERE, out.replace("hits", "scores")), "w"))
    n = sum(len(v) for v in hits.values()); ni = sum(1 for v in hits.values() if v)
    np_ = sum(1 for k in scores for j, c in scores[k].items() if c > 0)
    print("彩色影像 %d 張；方框 %d 個（%d 張圖有）；含方框的面板 %d 片" % (len(hits), n, ni, np_))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("show", ""), float(o.get("thr", 14)), o.get("out", "sq_marker_hits.json"))
