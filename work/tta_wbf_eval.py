# -*- coding: utf-8 -*-
"""偵測 TTA + WBF（Kaggle Global Wheat 前幾名的做法）在 IR 留出驗證圖上的效果（11/21）。
模型 = 現行 runs/IR（YOLO11m-seg 640，訓練時沒看過這 104 張 datasets/IR/images/val）。
每張圖做 aug（原圖 / 左右翻 / 上下翻 / 180°）偵測 → 遮罩轉最小外接矩形 ×1.02（同 infer.py points_v2）→ 轉回原座標；
融合：所有框依信心排序，IoU ≥ iou 的歸成一群（貪婪），群內四角（排成同一順序）依信心加權平均，
信心 = 群內平均信心 × min(群大小, n_aug) / n_aug（WBF 的縮放：只被少數視角找到的框信心降低）；保留信心 ≥ solar 門檻。
評分：官方 TIoU（official_metric.tiou_image），面板不分 solar / hotspot（只看外框）。
用法：python tta_wbf_eval.py [mod=IR] [augs=orig,h,v,hv] [iou=0.55] [refine=1（兩者都再經四角模型修正）] [run=IR_obb（改用旋轉框模型）]
"""
import json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import official_metric as M
from infer import to_polygon_v2
from grid_smooth import order

RUN = [None]   # run=IR_obb → 用旋轉框模型
TAGS_R = [("", "_s192")]   # tags=_sp,_s192sp,_s256sp → 用正式流程的自我訓練修正模型
AUG = {"orig": (False, False), "h": (True, False), "v": (False, True), "hv": (True, True)}


def detect(model, img, hflip, vflip, imgsz):
    H, W = img.shape[:2]
    x = img[:, ::-1] if hflip else img
    x = x[::-1] if vflip else x
    r = model.predict(np.ascontiguousarray(x), imgsz=imgsz, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
    out = []
    if getattr(r, "obb", None) is not None and r.masks is None:
        # 旋轉框模型（11/21 YOLO11-OBB）：直接是四角
        for q, c in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.tolist()):
            p = np.asarray(q, float)
            if hflip:
                p[:, 0] = W - p[:, 0]
            if vflip:
                p[:, 1] = H - p[:, 1]
            out.append((order(p), float(c)))
        return out
    if r.masks is not None:
        for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()):
            p = to_polygon_v2(xy, "IR")   # 四角（最小外接矩形 ×1.02）；EO 原流程是凸包，評估一律用四角以便融合
            if not p:
                continue
            p = np.asarray(p, float)
            if hflip:
                p[:, 0] = W - p[:, 0]
            if vflip:
                p[:, 1] = H - p[:, 1]
            out.append((order(p), float(c)))
    return out


def align(ref, q):
    """把 q 的四角排成和 ref 最接近的順序（循環位移 + 反向）。"""
    best, bq = 1e18, q
    for qq in (q, q[::-1]):
        for s in range(4):
            r = np.roll(qq, s, 0)
            d = ((r - ref) ** 2).sum()
            if d < best:
                best, bq = d, r
    return bq


def fuse(dets, n_aug, iou_thr):
    dets = sorted(dets, key=lambda t: -t[1])
    P = [Polygon(q).buffer(0) for q, _ in dets]
    used = [False] * len(dets); out = []
    for i in range(len(dets)):
        if used[i]:
            continue
        grp = [i]; used[i] = True
        for j in range(i + 1, len(dets)):
            if used[j] or not P[i].intersects(P[j]):
                continue
            u = P[i].union(P[j]).area
            if u > 0 and P[i].intersection(P[j]).area / u >= iou_thr:
                grp.append(j); used[j] = True
        ref = dets[i][0]
        qs = [align(ref, dets[j][0]) for j in grp]; ws = np.array([dets[j][1] for j in grp])
        q = (np.array(qs) * ws[:, None, None]).sum(0) / ws.sum()
        conf = ws.mean() * min(len(grp), n_aug) / n_aug
        out.append((q, conf))
    return out


def score(pred_polys, gt_polys):
    r, s = M.tiou_image([Polygon(p).buffer(0) for p in pred_polys], [Polygon(g).buffer(0) for g in gt_polys])
    return r, s, len(pred_polys), len(gt_polys)


def refine_all(nets, img, polys):
    """四角模型修正（沒看過留出圖的 quad_<MOD>.pt + quad_<MOD>_s192.pt 平均，1 次）。"""
    if not polys:
        return polys
    import quad_refine as Q
    rs = [Q.refine(n, img, [np.asarray(p).tolist() for p in polys], iters=1) for n in nets]
    return [sum(r[i] for r in rs) / len(rs) for i in range(len(polys))]


def main(mod, augs, iou_thr, do_refine=False):
    from ultralytics import YOLO
    nets = None
    if do_refine:
        sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
        import quad_refine as Q
        nets = [Q.load_net(mod, t) for t in TAGS_R[0]]
    model = YOLO(os.path.join(HERE, "runs", RUN[0] or mod, "weights", "best.pt"))
    thr = json.load(open(os.path.join(HERE, "thresholds.json")))["solar_panel"]
    imgsz = 640 if mod == "IR" else 1280
    vdir = os.path.join(HERE, "datasets", mod, "images", "val")
    names = sorted(f[:-4] for f in os.listdir(vdir) if f.endswith(".jpg"))
    acc = {k: np.zeros(4) for k in ("orig", "tta")}
    for n in names:
        img = cv2.imdecode(np.fromfile(os.path.join(vdir, n + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        d = json.load(open(os.path.join(ROOT, "9_16_train_set", "train", mod, "label", n + ".json"), encoding="utf-8"))
        gt = [s["points"] for s in d["shapes"] if s["label"] in ("solar_panel", "hotspot") and len(s["points"]) >= 3]
        per = {a: detect(model, img, *AUG[a], imgsz) for a in augs}
        base = [q for q, c in per["orig"] if c >= thr]
        fused = [q for q, c in fuse([t for a in augs for t in per[a]], len(augs), iou_thr) if c >= thr]
        if nets:
            base, fused = refine_all(nets, img, base), refine_all(nets, img, fused)
        acc["orig"] += score(base, gt); acc["tta"] += score(fused, gt)
        # 拆解（接進正式流程的兩種做法）：geo = 原本的框換成配對到的 TTA 框形（IoU ≥ .5），不增不減；
        # geo+add = 再補上沒配對到的 TTA 框（和原本的框重疊 ≤ 15%）
        PB = [Polygon(q).buffer(0) for q in base]; PF = [Polygon(q).buffer(0) for q in fused]
        geo, matched = [], set()
        for q, pb in zip(base, PB):
            best, bj = 0.5, None
            for j, pf in enumerate(PF):
                if pb.intersects(pf):
                    u = pb.union(pf).area
                    v = pb.intersection(pf).area / u if u > 0 else 0
                    if v >= best:
                        best, bj = v, j
            if bj is None:
                geo.append(q)
            else:
                geo.append(fused[bj]); matched.add(bj)
        add = [fused[j] for j in range(len(fused)) if j not in matched and
               max([PF[j].intersection(p).area / max(PF[j].area, 1e-9) for p in PB if PF[j].intersects(p)] or [0]) <= 0.15]
        acc.setdefault("geo", np.zeros(4)); acc.setdefault("geo+add", np.zeros(4))
        acc["geo"] += score(geo, gt); acc["geo+add"] += score(geo + add, gt)
    for k, (r, s, nP, nG) in acc.items():
        R, Pp = r / nG, s / nP
        print("%-5s 預測 %5d / GT %5d  recall %.4f  precision %.4f  F1-TIoU %.4f" % (k, nP, nG, R, Pp, 2 * R * Pp / (R + Pp)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    RUN[0] = o.get("run")
    if "tags" in o:
        TAGS_R[0] = tuple(o["tags"].split(","))
    main(o.get("mod", "IR"), o.get("augs", "orig,h,v,hv").split(","), float(o.get("iou", 0.55)), o.get("refine", "0") == "1")
