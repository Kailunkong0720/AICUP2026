# -*- coding: utf-8 -*-
"""EO 面板外框換成另一個模型（例如 YOLO11l）的凸包：fold 0 驗證 + 套用到提交檔。

poly_exp2.py：EO 凸包 YOLO11m 0.9243 → YOLO11l 0.9283。和 IR 的 geo_apply.py 相同做法：
面板集合維持原模型（避免改到 crack / 文字），每個 EO solar_panel 找新模型中 IoU 最高且 >= 0.5 的面板，
換成它的凸包；crack 不動。
用法：
  python geo_eo.py val [main=EO_of0] [aux=EO_of0_L]              fold 0 比較（只看面板外框）
  python geo_eo.py apply <輸入提交檔> <輸出提交檔> [run=EO_all_L]   套用到測試集（外框快取在 hulls_test_<run>.json）
"""
import glob, json, os, subprocess, sys
import cv2
import numpy as np
from geo_ensemble import iou

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def hull(xy):
    h = cv2.convexHull(np.asarray(xy, np.float32)).reshape(-1, 2)
    if len(h) > 100:
        h = h[:: int(np.ceil(len(h) / 100))]
    return h.astype(np.float64)


def predict_hulls(run, kp, conf=0.5):
    from ultralytics import YOLO
    model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))
    out = {}
    for key, path in kp:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        r = model.predict(img, imgsz=1280, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
        objs = []
        if r.masks is not None:
            for xy, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                if c >= conf and int(k) == 0 and len(xy) >= 3:
                    objs.append(hull(xy))
        out[key] = objs
    return out


def is_new_panel(p, others, med_area, newiou=0.3, min_rel=0.5):
    a = np.asarray(p, np.float32)
    area = cv2.contourArea(a)
    if area <= 0 or (med_area and area < min_rel * med_area):
        return False
    for q in others:
        b = np.asarray(q, np.float32)
        inter, _ = cv2.intersectConvexConvex(a, b)
        if inter / area >= newiou or inter / max(cv2.contourArea(b), 1e-6) >= newiou:
            return False
    return True


def predict_hulls_tiled(run, kp, conf=0.65, tiles=2, imgsz_full=1280):
    """整張圖偵測 + SAHI 式切塊補充（10/20 fold 0 驗證：EO 整張 1280 會漏抓約 14% 的小面板，
    2×2 切塊補回後 solar_panel TIoU 0.8432 → 0.9042）。切塊重疊 25%、各自放大到 1280；
    只補「碰不到切塊內部邊緣、和既有面板 IoU 都 < 0.3」的新面板。"""
    from ultralytics import YOLO
    model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))

    def pred(img, sz=1280):
        r = model.predict(img, imgsz=sz, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
        if r.masks is None:
            return []
        return [xy for xy, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist())
                if c >= conf and int(k) == 0 and len(xy) >= 3]
    out, n_extra = {}, 0
    for key, path in kp:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        # 整張圖用 imgsz_full 推論（10/20 fold 0：1280 0.8432、1600 0.8810、1920 原始解析度 0.9108）
        objs = [p for p in (hull(xy) for xy in pred(img, imgsz_full)) if len(p) >= 3]
        areas = [cv2.contourArea(p.astype(np.float32)) for p in objs]
        med = float(np.median(areas)) if len(areas) >= 3 else 0.0
        th, tw = (int(np.ceil(H / tiles * 1.25)), int(np.ceil(W / tiles * 1.25))) if tiles else (H, W)
        for y0 in (np.linspace(0, H - th, tiles).astype(int) if tiles else []):
            for x0 in np.linspace(0, W - tw, tiles).astype(int):
                for xy in pred(img[y0:y0 + th, x0:x0 + tw]):
                    xs, ys = xy[:, 0], xy[:, 1]
                    if (xs.min() < 3 and x0 > 0) or (ys.min() < 3 and y0 > 0) or \
                       (xs.max() > tw - 4 and x0 + tw < W) or (ys.max() > th - 4 and y0 + th < H):
                        continue
                    p = hull(xy + [x0, y0])
                    if len(p) < 3 or cv2.contourArea(p.astype(np.float32)) < 20:     # 退化成線 / 太小的碎片
                        continue
                    # 交集 / 自己、交集 / 對方都 < 0.3，且面積 ≥ 既有面板中位數的一半（擋掉近拍圖裡被當成面板的電池片）
                    if is_new_panel(p, objs, med):
                        objs.append(p); n_extra += 1
        out[key] = objs
    print("切塊補充 %d 片面板（%d 張）" % (n_extra, len(kp)), flush=True)
    return out


def replace(objs_main, cand):
    res, hit = [], 0
    for p in objs_main:
        c = [(iou(p, q), q) for q in cand]
        v, q = max(c, key=lambda t: t[0]) if c else (0, None)
        if v >= 0.5:
            res.append(q); hit += 1
        else:
            res.append(p)
    return res, hit


def run_val(main, aux):
    import official_metric as M
    from infer import image_list
    ids = json.load(open(os.path.join(HERE, "folds.json")))["0"]
    kp = [("train/EO/image/%s.jpg" % i, p) for i, p in image_list("val", "EO", "0")]
    gt0 = M.load_train_gt(ids, ("EO",))
    gt = {k: [{"label": "solar_panel", "points": o["points"]} for o in v] for k, v in gt0.items()}
    A = predict_hulls(main, kp, conf=0.65)
    B = predict_hulls(aux, kp, conf=0.5)
    R = {k: replace(A[k], B.get(k, []))[0] for k in A}
    for name, P in ((main, A), (aux, {k: [q for q in v] for k, v in B.items()}), ("%s 集合 + %s 外框" % (main, aux), R)):
        pred = {k: [{"label": "solar_panel", "points": p.tolist()} for p in v] for k, v in P.items()}
        print("%-30s %.4f" % (name, M.f1_tiou(pred, gt)[1]["solar_panel"]), flush=True)


def run_apply(src, out, run):
    cache = os.path.join(HERE, "hulls_test_%s.json" % run)
    if os.path.exists(cache):
        H = {k: [np.array(p) for p in v] for k, v in json.load(open(cache)).items()}
    else:
        files = sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", "EO", "image", "*.jpg")))
        H = predict_hulls(run, [("test/EO/image/" + os.path.basename(f), f) for f in files])
        json.dump({k: [p.tolist() for p in v] for k, v in H.items()}, open(cache, "w"))
    sub = json.load(open(os.path.join(ROOT, src), encoding="utf-8"))
    hit = keep = 0
    for k, objs in sub.items():
        if "/EO/" not in k:
            continue
        for o in objs:
            if o["label"] != "solar_panel":
                continue
            p = np.array(o["points"], np.float64)
            c = [(iou(p, q), q) for q in H.get(k, [])]
            v, q = max(c, key=lambda t: t[0]) if c else (0, None)
            if v >= 0.5:
                o["points"] = [[round(float(x), 1), round(float(y), 1)] for x, y in q]
                hit += 1
            else:
                keep += 1
    json.dump(sub, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print("EO 面板外框換成 %s 凸包 %d 個，保留原外框 %d 個" % (run, hit, keep))
    env = dict(os.environ, PYTHONUTF8="1")
    subprocess.run([sys.executable, os.path.join(ROOT, "author-kit_1012", "make_submission.py"), "--check",
                    os.path.join(ROOT, out)], env=env)


def run_set(src, out, run, tiles=0, imgsz_full=1280):
    """EO 面板集合整個換成新模型的預測（conf >= 0.65、凸包）；crack 不動，和 crack 重疊 IoU >= 0.5 的新面板丟掉。
    fold 0：YOLO11l 自己的集合 0.9278 > YOLO11m 0.9243（只換外框反而 0.9236）。"""
    cache = os.path.join(HERE, "hulls65_test_%s%s%s.json" % (run, "_t%dv2" % tiles if tiles else "",
                                                             "_f%d" % imgsz_full if imgsz_full != 1280 else ""))   # v2 = 含碎片過濾
    if os.path.exists(cache):
        H = {k: [np.array(p) for p in v] for k, v in json.load(open(cache)).items()}
    else:
        files = sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", "EO", "image", "*.jpg")))
        kp = [("test/EO/image/" + os.path.basename(f), f) for f in files]
        H = predict_hulls_tiled(run, kp, conf=0.65, tiles=tiles, imgsz_full=imgsz_full) if (tiles or imgsz_full != 1280) \
            else predict_hulls(run, kp, conf=0.65)
        json.dump({k: [p.tolist() for p in v] for k, v in H.items()}, open(cache, "w"))
    sub = json.load(open(os.path.join(ROOT, src), encoding="utf-8"))
    old = new = drop = 0
    for k in list(sub):
        if "/EO/" not in k:
            continue
        keep = [o for o in sub[k] if o["label"] != "solar_panel"]
        old += len(sub[k]) - len(keep)
        cracks = [np.array(o["points"], np.float64) for o in keep]
        add = []
        for p in H.get(k, []):
            if any(iou(p, c) >= 0.5 for c in cracks):
                drop += 1
                continue
            add.append({"label": "solar_panel", "points": [[round(float(x), 1), round(float(y), 1)] for x, y in p]})
        new += len(add)
        sub[k] = keep + add
    json.dump(sub, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print("EO 面板：原本 %d 片 → %s 的 %d 片（和 crack 重疊丟掉 %d）" % (old, run, new, drop))
    env = dict(os.environ, PYTHONUTF8="1")
    subprocess.run([sys.executable, os.path.join(ROOT, "author-kit_1012", "make_submission.py"), "--check",
                    os.path.join(ROOT, out)], env=env)


if __name__ == "__main__":
    if sys.argv[1] == "set":
        opts = dict(a.split("=", 1) for a in sys.argv[4:])
        run_set(sys.argv[2], sys.argv[3], opts.get("run", "EO_all_L"), int(opts.get("tiles", 0)),
                int(opts.get("imgsz_full", 1280)))
    elif sys.argv[1] == "val":
        opts = dict(a.split("=", 1) for a in sys.argv[2:])
        run_val(opts.get("main", "EO_of0"), opts.get("aux", "EO_of0_L"))
    else:
        opts = dict(a.split("=", 1) for a in sys.argv[4:])
        run_apply(sys.argv[2], sys.argv[3], opts.get("run", "EO_all_L"))
