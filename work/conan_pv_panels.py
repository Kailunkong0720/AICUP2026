# -*- coding: utf-8 -*-
"""conan-gpu 11/27：PV-HSD（真實 DJI 偽彩色 640×512）→ 面板層級 hotspot 資料。
1. 面板：用彩色流程同一個 IR 面板模型（runs/IR_obb1024，YOLO11m-OBB，imgsz 1024），輸入同彩色測試前處理 ir_color.normalize_ir。
2. 標籤：面板內含 PV-HSD 局部熱點框（框中心在面板內，或 交集 / 框面積 ≥ 0.5）= 1，否則 0；標註為空的圖全部 0。
3. 群組：檔名前綴（acquisition ID），留出群組 = group_split_summary.json 的 val_group_ids（同 Codex 的 YOLO 切分）。
輸出 D:\\AICUP_ext\\PV-HSD-2025\\conan_panels.json：{影像相對路徑: {"group", "val", "panels": [{"points", "conf", "label", "nbox"}]}}
用法：python conan_pv_panels.py [n=0（只跑前 n 張）] [conf=0.25] [viz=12（存幾張檢查圖到 D:\\AICUP_ext\\PV-HSD-2025\\conan_viz）]
"""
import glob, json, os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
PV = __import__("ext_path").dev(r"D:\AICUP_ext\PV-HSD-2025")
MODEL = os.path.join(HERE, "runs", "IR_obb1024", "weights", "best.pt")


def yolo_boxes(lbl, w, h):
    B = []
    if os.path.exists(lbl):
        for line in open(lbl, encoding="utf-8").read().split("\n"):
            t = line.split()
            if len(t) == 5:
                cx, cy, bw, bh = (float(v) for v in t[1:])
                B.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return B


def clean(pans, cmin=0.6, amin=0.5, amax=2.0, dang=12.0):
    """PV-HSD 是整個場景（屋頂、樹、邊界），測試圖背景是黑的 → 去掉背景誤偵測：
    信心 ≥ cmin、面積在同圖中位面積的 [amin, amax] 倍、長邊方向和同圖主方向差 ≤ dang 度。"""
    P = [q for q in pans if q["conf"] >= cmin]
    if len(P) < 3:
        return P
    def geo(q):
        (cx, cy), (w, h), a = cv2.minAreaRect(np.array(q["points"], np.float32))
        if w < h:
            a += 90
        return w * h, a % 180
    G = [geo(q) for q in P]
    med = np.median([g[0] for g in G])
    ang = np.array([g[1] for g in G]); h_, e_ = np.histogram(ang, bins=36, range=(0, 180)); dom = e_[np.argmax(h_)] + 2.5
    keep = []
    for q, (a, t) in zip(P, G):
        d = abs((t - dom + 90) % 180 - 90)
        if amin * med <= a <= amax * med and d <= dang:
            keep.append(q)
    return keep


def main(nmax, conf, nviz):
    from ultralytics import YOLO
    from ir_color import normalize_ir
    split = json.load(open(os.path.join(PV, "group_split_summary.json"), encoding="utf-8"))
    valg = set(split["val_group_ids"])
    imgs = sorted({os.path.normcase(p): p for p in glob.glob(os.path.join(PV, "data", "*", "images", "*.JPG")) +
                   glob.glob(os.path.join(PV, "data", "*", "images", "*.jpg"))}.values())   # Windows 不分大小寫 → 去重
    if nmax:
        rng = np.random.RandomState(0); imgs = [imgs[i] for i in sorted(rng.choice(len(imgs), nmax, replace=False))]
    model = YOLO(MODEL); names = model.names
    out = {}; t0 = time.time(); os.makedirs(os.path.join(PV, "conan_viz"), exist_ok=True)
    for n, p in enumerate(imgs):
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR); h, w = im.shape[:2]
        g = normalize_ir(im)
        r = model.predict(g, imgsz=1024, conf=conf, iou=0.6, max_det=300, verbose=False)[0]
        stem = os.path.splitext(os.path.basename(p))[0]
        hb = yolo_boxes(os.path.join(os.path.dirname(os.path.dirname(p)), "labels", stem + ".txt"), w, h)
        pans = []
        if r.obb is not None:
            for poly, c, k in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.tolist(), r.obb.cls.tolist()):
                if names[int(k)] != "solar_panel":
                    continue
                pp = poly.astype(np.float32); area = cv2.contourArea(pp); nb = 0
                for x0, y0, x1, y1 in hb:
                    inside = cv2.pointPolygonTest(pp, ((x0 + x1) / 2, (y0 + y1) / 2), False) >= 0
                    if not inside:
                        box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
                        inter, _ = cv2.intersectConvexConvex(pp, box)
                        inside = inter / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5
                    nb += int(inside)
                pans.append(dict(points=np.round(pp, 1).tolist(), conf=round(c, 4), label=int(nb > 0), nbox=nb))
        pans = clean(pans)
        grp = stem.split("_", 1)[0]
        out[os.path.relpath(p, PV).replace("\\", "/")] = dict(group=grp, val=grp in valg, panels=pans, nhot=len(hb))
        if n < nviz:
            v = im.copy()
            for q in pans:
                cv2.polylines(v, [np.round(np.array(q["points"])).astype(np.int32)], True, (0, 0, 255) if q["label"] else (0, 255, 0), 2)
            for x0, y0, x1, y1 in hb:
                cv2.rectangle(v, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 0), 1)
            cv2.imencode(".jpg", v)[1].tofile(os.path.join(PV, "conan_viz", "%02d_%s.jpg" % (n, stem)))
        if (n + 1) % 500 == 0:
            print("%d/%d（%.0f s）" % (n + 1, len(imgs), time.time() - t0), flush=True)
    path = os.path.join(PV, "conan_panels.json" if not nmax else "conan_panels_sample.json")
    json.dump(out, open(path, "w"))
    P = [q for v in out.values() for q in v["panels"]]
    print("→ %s：影像 %d、面板 %d（每圖 %.1f）、hotspot 面板 %d（%.1f%%）、局部熱點框 %d；%.0f s" % (
        path, len(out), len(P), len(P) / max(len(out), 1), sum(q["label"] for q in P), 100 * np.mean([q["label"] for q in P]) if P else 0,
        sum(v["nhot"] for v in out.values()), time.time() - t0), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("n", 0)), float(o.get("conf", 0.25)), int(o.get("viz", 12)))
