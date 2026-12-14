# -*- coding: utf-8 -*-
"""面板分割的切塊推論（SAHI 式）：整張圖偵測為基礎，再把影像切成 N×N 塊（重疊 25%）各自放大偵測，
只補進「和既有面板都不重疊（IoU < 0.3）、而且不碰到切塊內部邊緣」的新面板 → 目標是補回遠拍密集影像漏抓的小面板。
用官方評分（official_metric.f1_tiou，只看 solar_panel 外框）比較 基礎 vs 基礎＋切塊補充。
驗證集：EO 用 fold 0 模型（EO_f0_strong）＋ fold 0；IR 用原本的 IR 模型（訓練時排除 val_ids.txt）＋ val_ids。
用法：python panel_tile_eval.py EO|IR [tiles=2] [conf=0.65]
"""
import json, os, sys
import cv2
import numpy as np
from ultralytics import YOLO
import official_metric as M
from infer import image_list, to_polygon_v2
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = {"EO": ("EO_f0_strong", 1280, "0"), "IR": ("IR", 640, None)}


def poly_iou(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    ua = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return inter / ua if ua > 0 else 0.0


def is_new_panel(p, others, med_area, newiou=0.3, min_rel=0.5):
    """切塊補充的面板要是「真的新面板」：
    ① 和既有面板都不重疊：交集 / 自己面積、交集 / 對方面積 都 < newiou（只看 IoU 會漏掉「大面板裡的小碎片」：
       10/20 近拍圖 3×3 切塊把電池片當面板，一張補了 279 片）；
    ② 面積不能遠小於同一張圖既有面板的中位數（< min_rel 倍視為碎片）。"""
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


def predict(model, img, imgsz, conf):
    r = model.predict(img, imgsz=imgsz, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
    if r.masks is None:
        return []
    return [xy for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()) if c >= conf and len(xy) >= 3]


def tile_extra(model, img, imgsz, conf, tiles, base_polys, mod, newiou=0.3):
    H, W = img.shape[:2]
    th, tw = int(np.ceil(H / tiles * 1.25)), int(np.ceil(W / tiles * 1.25))
    extra = []
    areas = [cv2.contourArea(np.asarray(q, np.float32)) for q in base_polys]
    med = float(np.median(areas)) if len(areas) >= 3 else 0.0
    for y0 in np.linspace(0, H - th, tiles).astype(int):
        for x0 in np.linspace(0, W - tw, tiles).astype(int):
            for xy in predict(model, img[y0:y0 + th, x0:x0 + tw], imgsz, conf):
                xs, ys = xy[:, 0], xy[:, 1]
                # 碰到切塊內部邊緣（不是整張圖的邊）→ 可能是被切斷的面板，不用
                if (xs.min() < 3 and x0 > 0) or (ys.min() < 3 and y0 > 0) or \
                   (xs.max() > tw - 4 and x0 + tw < W) or (ys.max() > th - 4 and y0 + th < H):
                    continue
                p = to_polygon_v2(xy + [x0, y0], mod)
                if p and is_new_panel(p, base_polys + extra, med, newiou):
                    extra.append(p)
    return extra


def main(mod, tiles=2, conf=0.65, conf_extra=None, imgsz_full=None, newiou=0.3, run=None):
    """conf_extra：切塊補充面板的信心門檻（預設同 conf）；imgsz_full：整張圖改用其他解析度推論；run：換模型。"""
    run0, imgsz, fold = CFG[mod]
    run = run or run0
    imgsz = int(os.environ.get("PANEL_IMGSZ", imgsz))      # 換成用其他解析度訓練的模型時（例如 1600）
    conf_extra = conf if conf_extra is None else conf_extra
    model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))
    items = image_list("val", mod, fold)
    ids = [i for i, _ in items]
    gt0 = M.load_train_gt(ids, (mod,))
    gt = {k: [{"label": "solar_panel", "points": o["points"]} for o in v] for k, v in gt0.items()}
    base, plus = {}, {}
    n_extra = 0
    for i, path in items:
        key = "train/%s/image/%s.jpg" % (mod, i)
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if mod == "IR":
            img = normalize_ir(img)
        polys = [p for p in (to_polygon_v2(xy, mod) for xy in predict(model, img, imgsz_full or imgsz, conf)) if p]
        extra = tile_extra(model, img, imgsz, conf_extra, tiles, polys, mod, newiou) if tiles else []
        n_extra += len(extra)
        base[key] = [{"label": "solar_panel", "points": p} for p in polys]
        plus[key] = base[key] + [{"label": "solar_panel", "points": p} for p in extra]
    n_gt = sum(len(v) for v in gt.values())
    print("%s %s @%d（整張 %s）tiles=%d conf=%.2f/%.2f newiou=%.2f：%d 張、GT 面板 %d、整張圖偵測 %d、切塊補充 %d" % (
        mod, run, imgsz, imgsz_full or imgsz, tiles, conf, conf_extra, newiou, len(items), n_gt,
        sum(len(v) for v in base.values()), n_extra), flush=True)
    for name, pred in (("整張圖", base), ("整張圖＋切塊補充", plus)):
        print("  %-16s solar_panel TIoU %.4f" % (name, M.f1_tiou(pred, gt, keys=list(gt))[1]["solar_panel"]), flush=True)
    if os.environ.get("PANEL_SAVE"):
        json.dump({"pred": plus, "gt": gt}, open(os.path.join(HERE, os.environ["PANEL_SAVE"]), "w"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], int(o.get("tiles", 2)), float(o.get("conf", 0.65)),
         float(o["conf_extra"]) if "conf_extra" in o else None, int(o["imgsz_full"]) if "imgsz_full" in o else None,
         float(o.get("newiou", 0.3)), o.get("run"))
