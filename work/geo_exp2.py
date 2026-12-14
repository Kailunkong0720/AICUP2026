# -*- coding: utf-8 -*-
"""面板外框幾何實驗第 2 輪：翻轉 TTA、多模型平均、信心門檻、放大倍數（fold 0，官方 TIoU，只看外框）。

geo_ensemble.py 顯示 1024 外接矩形 0.9155 > 640 的 0.897，兩者平均 0.913。這裡再試：
  - 同一模型的左右 / 上下翻轉預測，矩形角點對齊後平均（TTA）
  - 多個模型（640 / 1024 / 1280 / yolo11l）平均
  - 主模型的信心門檻（決定哪些面板要送出）
每個 (模型, 尺寸, 翻轉) 的矩形先快取到 geo_cache/，之後組合不用重跑。
用法：
  python geo_exp2.py cache <run> <imgsz> [flips=n,h,v]     預測並快取
  python geo_exp2.py eval <run:imgsz[:flips]> [<run:imgsz[:flips]> ...]   第一個是主模型（決定面板集合）
  python geo_exp2.py eval_param ...   同上，但改成平均矩形參數（中心、寬高、角度），不平均角點
  run 寫成 <run>@last 代表用 last.pt
"""
import json, os, sys
import cv2
import numpy as np
from geo_ensemble import rect, align_avg, iou, scale, order
import official_metric as M

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "geo_cache")
MATCH_IOU = 0.5


def cache_path(run, imgsz, flip):
    return os.path.join(CACHE, "%s_%s_%s.json" % (run, imgsz, flip))


def predict(run, imgsz, flips, fold="0"):
    from ultralytics import YOLO
    from infer import image_list
    from ir_color import normalize_ir
    os.makedirs(CACHE, exist_ok=True)
    # run 可寫成 <run>@last 改用 last.pt（比較最後一輪和 best.pt）
    name, _, w = run.partition("@")
    model = YOLO(os.path.join(HERE, "runs", name, "weights", (w or "best") + ".pt"))
    kp = [("train/IR/image/%s.jpg" % i, p) for i, p in image_list("val", "IR", fold)]
    for fl in flips:
        out = {}
        for key, path in kp:
            img = normalize_ir(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR))
            H, W = img.shape[:2]
            if fl == "h":
                img = img[:, ::-1]
            elif fl == "v":
                img = img[::-1]
            r = model.predict(np.ascontiguousarray(img), imgsz=imgsz, conf=0.05, iou=0.6, max_det=300,
                              retina_masks=True, verbose=False)[0]
            objs = []
            if r.masks is not None:
                for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()):
                    if c < 0.3 or len(xy) < 3:
                        continue
                    xy = np.asarray(xy, np.float64)
                    if fl == "h":
                        xy[:, 0] = W - xy[:, 0]
                    elif fl == "v":
                        xy[:, 1] = H - xy[:, 1]
                    objs.append([rect(xy).round(2).tolist(), round(c, 4)])
            out[key] = objs
        json.dump(out, open(cache_path(run, imgsz, fl), "w"))
        print("cached", run, imgsz, fl, sum(len(v) for v in out.values()), flush=True)


def load(spec):
    """spec = run:imgsz[:flips]，flips 例如 nhv（預設 n）。回傳 [來源...]，每個來源 {key: [(rect, conf)]}"""
    parts = spec.split(":")
    run, imgsz = parts[0], parts[1]
    flips = parts[2] if len(parts) > 2 else "n"
    res = []
    for fl in flips:
        d = json.load(open(cache_path(run, imgsz, fl)))
        res.append({k: [(np.array(p), c) for p, c in v] for k, v in d.items()})
    return res


def fuse(main, aux, thr, aux_thr=0.3):
    out = {}
    for k, objs in main.items():
        fused = []
        for p, c in objs:
            if c < thr:
                continue
            group = [order(p)]
            for src in aux:
                cand = [(iou(p, q), q) for q, cq in src.get(k, []) if cq >= aux_thr]
                if cand:
                    v, q = max(cand, key=lambda t: t[0])
                    if v >= MATCH_IOU:
                        a = order(p)
                        group.append(min((np.roll(order(q), s, 0) for s in range(4)),
                                         key=lambda z: np.abs(z - a).sum()))
            fused.append(np.mean(group, 0))
        out[k] = fused
    return out


def rect_params(p):
    """矩形 -> (cx, cy, w, h, 角度)，角度正規化到 [-45, 45)，w/h 跟著交換，方便不同模型的矩形直接平均。"""
    (cx, cy), (w, h), a = cv2.minAreaRect(np.asarray(p, np.float32))
    while a >= 45:
        a -= 90; w, h = h, w
    while a < -45:
        a += 90; w, h = h, w
    return np.array([cx, cy, w, h, a])


def fuse_param(main, aux, thr, aux_thr=0.3):
    """角點平均會讓矩形變小（角點對應錯開），改成平均中心、寬高、角度。"""
    out = {}
    for k, objs in main.items():
        fused = []
        for p, c in objs:
            if c < thr:
                continue
            group = [rect_params(p)]
            for src in aux:
                cand = [(iou(p, q), q) for q, cq in src.get(k, []) if cq >= aux_thr]
                if cand:
                    v, q = max(cand, key=lambda t: t[0])
                    if v >= MATCH_IOU:
                        group.append(rect_params(q))
            g = np.array(group)
            if np.ptp(g[:, 4]) > 45:          # 角度跨過 ±45 邊界：該片不平均
                g = g[:1]
            cx, cy, w, h, a = g.mean(0)
            fused.append(cv2.boxPoints(((cx, cy), (w, h), a)).astype(np.float64))
        out[k] = fused
    return out


def evaluate(specs, fold="0", mode="corner"):
    ids = json.load(open(os.path.join(HERE, "folds.json")))[fold]
    gt0 = M.load_train_gt(ids, ("IR",))
    gt = {k: [{"label": "solar_panel", "points": o["points"]} for o in v] for k, v in gt0.items()}
    srcs = [s for spec in specs for s in load(spec)]
    main, aux = srcs[0], srcs[1:]
    print("組合（%s）：" % mode, " + ".join(specs), flush=True)
    for thr in (0.65,):
        R = (fuse_param if mode == "param" else fuse)(main, aux, thr)
        row = []
        for s in (1.0, 1.01, 1.02, 1.03):
            pred = {k: [{"label": "solar_panel", "points": scale(p, s).tolist()} for p in v] for k, v in R.items()}
            row.append(M.f1_tiou(pred, gt)[1]["solar_panel"])
        print("  conf>=%.2f  ×1.00 %.4f | ×1.01 %.4f | ×1.02 %.4f | ×1.03 %.4f" % ((thr,) + tuple(row)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        opts = dict(a.split("=", 1) for a in sys.argv[4:])
        predict(sys.argv[2], int(sys.argv[3]), opts.get("flips", "n,h,v").split(","))
    elif sys.argv[1] == "eval_param":
        evaluate(sys.argv[2:], mode="param")
    else:
        evaluate(sys.argv[2:])
