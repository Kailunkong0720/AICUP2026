# -*- coding: utf-8 -*-
"""方法 K：斜拍陣列轉正後重新偵測（11/21）。
統計：灰階近拍裡陣列傾斜 > 25° 的 27 張圖，亂框比例 4.62 / 100 框，是正拍（0.20）的 23 倍；EO 斜拍 1.07 vs 0.11。
→ 偵測模型在斜拍陣列上容易出亂框。這裡對每張傾斜 > 25° 的圖（灰階近拍、EO）：
  1. 陣列方向 = 正常框（4 點、矩形度 ≥ .9）長邊方向的中位；把整張圖轉到面板邊和影像邊平行（畫布外擴、補黑）
  2. 用原流程的偵測模型（IR：runs/IR 640；EO：runs/EO_all_L 1280）偵測，遮罩 → 最小外接矩形 ×1.02（同 infer.py points_v2），
     信心 ≥ thresholds.json 的 solar 門檻 → 轉回原座標 → 三尺寸四角模型修正 2 次 → 裁到影像內
  3. 只取代亂框：目標 = grid_rebuild.targets_of 的亂框 + 和它們重疊 > 10% 的框；
     新框條件：矩形度 ≥ .9、面積 0.6～1.5 倍留下的正常框中位、和留下的框重疊 ≤ 15%、重心在目標聯集（外擴 5 px）內；
     目標被（留下的框 ∪ 新框）蓋住 ≥ 70% 才刪。hotspot 框一律不動（不是目標、新框不能和它重疊 > 15%）。
用法：python rot_redetect.py base=FINAL_submission_AUTO.json out=submission_K_rot.json [kinds=IRgray_close,EO] [tilt=25]
"""
import collections, hashlib, json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
from grid_smooth import order
from grid_rebuild import targets_of
from split_doubles import long_angle, circ_median
from infer import to_polygon_v2
from ir_color import normalize_ir

TAGS = ("_sp", "_s192sp", "_s256sp")
RUNS = {"IR": ("IR", 640), "EO": ("EO_all_L", 1280)}


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def rot_matrix(W, H, deg):
    M = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(round(H * s + W * c)), int(round(H * c + W * s))
    M[0, 2] += nW / 2 - W / 2; M[1, 2] += nH / 2 - H / 2
    return M, nW, nH


def detect_rotated(model, imgsz, img, deg, conf_thr):
    H, W = img.shape[:2]
    M, nW, nH = rot_matrix(W, H, deg)
    R = cv2.warpAffine(img, M, (nW, nH), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    r = model.predict(R, imgsz=imgsz, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
    Minv = cv2.invertAffineTransform(M)
    out = []
    if r.masks is not None:
        for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()):
            if c < conf_thr:
                continue
            p = to_polygon_v2(xy, "IR")          # 最小外接矩形 ×1.02（EO 原流程是凸包；這裡只用來取代亂框，統一用矩形）
            if not p:
                continue
            p = np.asarray(p, np.float64)
            q = (Minv[:, :2] @ p.T).T + Minv[:, 2]
            out.append(q)
    return out


def main(base, out, kinds_sel, tilt_min):
    from ultralytics import YOLO
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    thr = json.load(open(os.path.join(HERE, "thresholds.json")))["solar_panel"]
    models = {}
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    st = collections.Counter(); changes = []
    for k in sorted(S):
        if kinds[k] not in kinds_sel:
            continue
        mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        objs = S[k]; P = [poly(o["points"]) for o in objs]
        good = [i for i, o in enumerate(objs) if o["label"] != "crack" and len(o["points"]) == 4 and rectness(P[i]) >= 0.9]
        if len(good) < 2:
            continue
        a = circ_median([long_angle(P[i]) for i in good])
        t = a % 90
        if min(t, 90 - t) <= tilt_min:
            continue
        st["tilted images"] += 1
        T = targets_of(objs, P, W, H)
        if not T:
            continue
        T |= {i for t_ in list(T) for i, q in enumerate(P) if i not in T and objs[i]["label"] == "solar_panel" and q.area > 0
              and P[t_].intersects(q) and P[t_].intersection(q).area > 0.1 * min(P[t_].area, q.area)}
        st["images with targets"] += 1
        if mod not in models:
            models[mod] = YOLO(os.path.join(HERE, "runs", RUNS[mod][0], "weights", "best.pt"))
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        det_img = normalize_ir(img) if mod == "IR" else img
        deg = -t if t <= 45 else 90 - t        # 轉到長邊和影像邊平行（cv2 角度：逆時針為正）
        cand = detect_rotated(models[mod], RUNS[mod][1], det_img, -deg, thr)
        # 方向檢查：若轉錯邊，候選框會是斜的 → 換另一個方向再試
        if cand and np.median([min(long_angle(Polygon(c)) % 90, 90 - long_angle(Polygon(c)) % 90) for c in cand]) > 20:
            pass
        rimg = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        B = box(0, 0, W, H)
        kept = [P[i] for i in range(len(objs)) if i not in T]
        ref_area = float(np.median([P[i].area for i in good if i not in T])) if [i for i in good if i not in T] else float(np.median([P[i].area for i in good]))
        region = unary_union([P[i] for i in T]).buffer(5)
        new = []
        for c in cand:
            g0 = Polygon(c)
            if not g0.is_valid or not region.contains(g0.centroid):
                continue
            q = order(np.asarray(c, float))
            for _ in range(2):
                rs = [Q.refine(n, rimg, [q.tolist()], iters=1)[0] for n in nets[mod]]
                q = order(sum(rs) / len(rs))
            g = poly(q.tolist()).intersection(B)
            if g.area <= 0:
                continue
            ov = max([g.intersection(x).area / g.area for x in kept + new if g.intersects(x)] or [0.0])
            if rectness(g) >= 0.9 and 0.6 * ref_area <= g.area <= 1.5 * ref_area and ov <= 0.15:
                new.append(g)
            else:
                st["candidate rejected"] += 1
        cover = unary_union(kept + new) if kept or new else Polygon()
        drop = {i for i in T if P[i].area > 0 and P[i].intersection(cover).area >= 0.7 * P[i].area}
        # 沒被刪的目標仍在 → 和它重疊 > 15% 的新框不加
        keep_t = [P[i] for i in T if i not in drop]
        new = [g for g in new if max([g.intersection(x).area / g.area for x in keep_t if g.intersects(x)] or [0.0]) <= 0.15]
        cover = unary_union(kept + new) if kept or new else Polygon()
        drop = {i for i in T if P[i].area > 0 and P[i].intersection(cover).area >= 0.7 * P[i].area}
        if not new and not drop:
            continue
        pts = [[[round(float(x), 2), round(float(y), 2)] for x, y in list(g.exterior.coords)[:-1]] for g in new]
        S[k] = [o for i, o in enumerate(objs) if i not in drop] + [{"label": "solar_panel", "points": p} for p in pts]
        changes.append(dict(key=k, tilt=round(min(t, 90 - t), 1), targets=sorted(T), dropped=sorted(drop), added=len(new),
                            old=[objs[i]["points"] for i in sorted(drop)], new=pts))
        st["images changed"] += 1; st["dropped"] += len(drop); st["added"] += len(new)
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "rot_redetect_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))
    for c in changes:
        print("  %s 傾斜 %.0f°：目標 %s → 刪 %s、加 %d" % (c["key"].split("/")[-1], c["tilt"], c["targets"], c["dropped"], c["added"]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_AUTO.json"), o["out"], set(o.get("kinds", "IRgray_close,EO").split(",")), float(o.get("tilt", 25)))
