# -*- coding: utf-8 -*-
"""EO 面板外框「貼邊」修正（不需訓練）：fold 0 上漏抓已補齊（切塊後 99.75%），剩下誤差幾乎都是外框位置（配對 IoU 平均 0.926）。
做法：每片面板的凸包 → 擬合四邊形（approxPolyN 4）→ 每條邊沿法線方向在 ±R 像素內平移，找影像上「邊線特徵」最強的位置
（EO 面板之間是亮的鋁框 / 縫隙；比較幾種特徵：亮度、亮度梯度），四條邊各自平移後重新求交點得到新四邊形。
用 fold 0（panel_tile_eval.py PANEL_SAVE 存的預測）+ 官方評分比較。
用法：python snap_eval.py [pred=panel_f0_t3.json]
"""
import json, os, sys
import cv2
import numpy as np
import official_metric as M

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(os.path.dirname(HERE), "9_16_train_set", "train")


def quad_of(poly):
    h = cv2.convexHull(np.asarray(poly, np.float32))
    try:
        q = cv2.approxPolyN(h, 4, ensure_convex=True).reshape(-1, 2).astype(np.float64)
    except cv2.error:
        q = cv2.boxPoints(cv2.minAreaRect(h)).astype(np.float64)
    if len(q) != 4:
        q = cv2.boxPoints(cv2.minAreaRect(h)).astype(np.float64)
    if cv2.contourArea(q.astype(np.float32), oriented=True) < 0:   # 統一成同一個方向，法線才會一致朝外
        q = q[::-1]
    return q


CROSS_SHIFT = 2.0


def line_intersect(p1, d1, p2, d2):
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def snap(q, feat, R=6, step=0.5, trim=0.15, mode="max"):
    """q：四邊形（逆時針 / 順時針一致）；feat：特徵圖（float）。回傳新四邊形或 None。"""
    H, W = feat.shape
    offs = np.arange(-R, R + 1e-6, step)
    lines = []
    c = q.mean(0)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        if L < 8:
            return None
        d = d / L
        n = np.array([-d[1], d[0]])
        if np.dot(n, (a + b) / 2 - c) < 0:      # 法線朝外
            n = -n
        ts = np.linspace(trim, 1 - trim, max(8, int(L * (1 - 2 * trim) / 2)))
        base = a[None] + ts[:, None] * (b - a)[None]
        scores = []
        for o in offs:
            pts = base + o * n
            x = np.clip(pts[:, 0], 0, W - 1); y = np.clip(pts[:, 1], 0, H - 1)
            scores.append(cv2.remap(feat, x.astype(np.float32)[None], y.astype(np.float32)[None],
                                    cv2.INTER_LINEAR).mean())
        scores = np.array(scores)
        if mode == "cross":
            # 面板內部機率沿法線往外掉到 0.5 以下的第一個位置（內部標註內縮 2 px → 加回 shift）
            below = np.where(scores < 0.5)[0]
            inside = np.where(scores >= 0.5)[0]
            if len(below) == 0 or len(inside) == 0:
                o_best = 0.0
            else:
                first_in = inside[0]
                after = below[below > first_in]
                o_best = (offs[after[0]] if len(after) else offs[-1]) + CROSS_SHIFT
        else:
            o_best = offs[np.argmax(scores)] if mode == "max" else offs[np.argmin(scores)]
        lines.append((a + o_best * n, d))
    out = []
    for i in range(4):
        p = line_intersect(lines[i - 1][0], lines[i - 1][1], lines[i][0], lines[i][1])
        if p is None:
            return None
        out.append(p)
    out = np.array(out)
    if cv2.contourArea(out.astype(np.float32)) < 0.7 * cv2.contourArea(q.astype(np.float32)):
        return None
    return out


def main(pred_file, edge_dir=None):
    D = json.load(open(os.path.join(HERE, pred_file)))
    gt = D["gt"]
    feats_cache = {}
    variants = {"hull（現行）": {}, "quad": {}}
    if edge_dir:     # UNet++ 學出來的邊界 / 內部機率圖
        configs = [("學習邊界 R2", "edge", 2, "max"), ("內部轉折 R4", "inner", 4, "cross"),
                   ("內部轉折 R6", "inner", 6, "cross"), ("內部轉折 R8", "inner", 8, "cross")]
    else:
        configs = [("亮度 max R4", "gray", 4, "max"), ("亮度 max R8", "gray", 8, "max"),
                   ("梯度 max R4", "grad", 4, "max"), ("梯度 max R8", "grad", 8, "max"),
                   ("亮度 min R4", "gray", 4, "min")]
    for name, *_ in configs:
        variants[name] = {}
    for k, objs in D["pred"].items():
        img = cv2.imdecode(np.fromfile(os.path.join(TRAIN, "EO", "image", os.path.basename(k)), np.uint8), cv2.IMREAD_GRAYSCALE)
        g = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        F = {"gray": g, "grad": np.hypot(gx, gy)}
        if edge_dir:
            e = cv2.imdecode(np.fromfile(os.path.join(HERE, edge_dir, os.path.splitext(os.path.basename(k))[0] + ".png"),
                                         np.uint8), cv2.IMREAD_GRAYSCALE)
            F["edge"] = e.astype(np.float32) / 255.0
            ip = os.path.join(HERE, edge_dir + "_inner", os.path.splitext(os.path.basename(k))[0] + ".png")
            if os.path.exists(ip):
                F["inner"] = cv2.imdecode(np.fromfile(ip, np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        for v in variants.values():
            v[k] = []
        for o in objs:
            q = quad_of(o["points"])
            variants["hull（現行）"][k].append(o)
            variants["quad"][k].append({"label": "solar_panel", "points": q.tolist()})
            for name, f, R, mode in configs:
                s = snap(q, F[f], R=R, mode=mode)
                variants[name][k].append({"label": "solar_panel", "points": (s if s is not None else q).tolist()})
    for name, pred in variants.items():
        print("%-14s solar_panel TIoU %.4f" % (name, M.f1_tiou(pred, gt, keys=list(gt))[1]["solar_panel"]), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("pred", "panel_f0_t3.json"), o.get("edge"))
