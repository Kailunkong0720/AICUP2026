# -*- coding: utf-8 -*-
"""斜拍陣列的 OBB 驗證（11/19）：分割（現行做法）vs 旋轉框（YOLO11-OBB），兩者用同一個切分訓練
（訓練 = 除 G01、G07 以外的 IR 700 張；留出 = G01 + G07 346 張，其中 33 張陣列傾斜 > 25°），沒看過留出圖。
流程和 quad_refine val / tta_formal_val 相同：偵測（門檻 THR）→ 四角（分割：最小外接矩形 ×1.02；OBB：直接四角）
→ 前景裁切 fg → 殘骸 artifacts → 合併 merge_image → 重疊 fix_image → 四角模型修正（正式 _sp 三模型平均，1 次）→ 官方 TIoU。
三個層級：raw（偵測）、chain（前處理後）、refined（再修正）；分斜拍 / 正拍 / 全部。
注意：四角修正模型訓練時看過 G01（refined 兩邊都偏樂觀，但同一個修正模型，相對比較仍公平）；面板不分 solar / hotspot。
用法：python g0107_eval.py
      python g0107_eval.py val=dense4 arms=seg:IR_dense4_seg:640,obb:IR_dense4_obb:640,obb1024:IR_dense4_obb1024:1024
      （11/19 密集場地留出：G06 + G08 + G09 + G12；arms = 名稱:run:imgsz，名稱含 obb 的當旋轉框）
"""
import collections, csv, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
import official_metric as Mt
from geom_fg_refine_val import poly_v2, THR, load_gt
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
from ovfix_val import fg
from ir_color import normalize_ir
from split_doubles import long_angle, circ_median
from shapely.geometry import Polygon

NAMES = {0: "solar_panel", 1: "hotspot"}


def detect(model, img, obb, imgsz=640):
    r = model.predict(img, imgsz=imgsz, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
    out = []
    if obb:
        if r.obb is not None:
            for q, c, k in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.tolist(), r.obb.cls.tolist()):
                lab = NAMES[int(k)]
                if c >= THR[lab]:
                    out.append({"label": lab, "points": np.asarray(q, float).round(1).tolist()})
    elif r.masks is not None:
        for xy, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            lab = NAMES[int(k)]
            p = poly_v2(xy, "IR")
            if c >= THR[lab] and p:
                out.append({"label": lab, "points": p})
    return out


def chain(img, o0):
    f = fg(img, o0, "IR"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
    f, _ = merge_image(f, 640, 512); f, _ = fix_image(f)
    return [o["points"] for o in f]


def main(val="g0107", arms="seg:IR_g0107_seg:640,obb:IR_g0107_obb:640", dump=None):
    from ultralytics import YOLO
    from build_fg_refined_submission import short_side
    spec = [a.split(":") for a in arms.split(",")]
    DUMP = {}
    models = {n: (YOLO(os.path.join(HERE, "runs", r, "weights", "best.pt")), int(sz)) for n, r, sz in spec}
    nets = [Q.load_net("IR", t) for t in ("_sp", "_s192sp", "_s256sp")]
    names = [l.strip().split("/")[-1][:-4] for l in open(os.path.join(HERE, "datasets_all", "IR", "%s_val.txt" % val)) if l.strip()]
    group_csv = os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv")
    site_by_image = {r["frame_id"]: r["group"] for r in csv.DictReader(open(group_csv, encoding="utf-8"))}
    acc = collections.defaultdict(lambda: np.zeros(4)); ntilt = 0
    for i in names:
        img = Q.imread(os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", i + ".jpg"))
        G = load_gt("IR", i)
        GP = [Polygon(g).buffer(0) for g in G if len(g) == 4]
        GP = [p for p in GP if p.area > 0 and p.area / p.minimum_rotated_rectangle.area >= 0.9]
        t = circ_median([long_angle(p) for p in GP]) % 90 if len(GP) >= 2 else 0
        grp = "tilted" if min(t, 90 - t) > 25 else "upright"
        ntilt += grp == "tilted"
        site = site_by_image.get(i, "unknown_site")
        kind = "dense" if short_side([{"points": g} for g in G]) < 40 else "close"
        det_img = normalize_ir(img)
        for arm, (model, sz) in models.items():
            o0 = detect(model, det_img, "obb" in arm, sz)
            raw = [o["points"] for o in o0]
            ch = chain(img, o0)
            if ch:
                rs = [Q.refine(n, img, ch, iters=1) for n in nets]
                rf = [sum(r[k] for r in rs) / len(rs) for k in range(len(ch))]
            else:
                rf = []
            if dump:
                DUMP.setdefault(i, {"G": G, "tilt": grp, "kind": kind})[arm] = [np.asarray(p, float).tolist() for p in rf]
            for lvl, polys in (("raw", raw), ("chain", ch), ("refined", rf)):
                P = [Mt.to_poly(p) for p in polys]; Gp = [Mt.to_poly(g) for g in G]
                r, s = Mt.tiou_image(P, Gp)
                for g2 in (grp, kind, site, "all"):
                    acc[(g2, lvl, arm)] += [r, s, len(Gp), len(P)]
    if dump:
        pickle.dump(DUMP, open(os.path.join(HERE, dump), "wb"))
    print("留出 G01 + G07：%d 張（斜拍 %d）" % (len(names), ntilt))
    site_groups = sorted({site_by_image.get(i, "unknown_site") for i in names})
    summary_groups = ("tilted", "upright", "close", "dense") + tuple(site_groups) + ("all",)
    for g2 in summary_groups:
        if not any(k[0] == g2 for k in acc):
            continue
        for lvl in ("raw", "chain", "refined"):
            row = []
            for arm in models:
                r, s, nG, nP = acc[(g2, lvl, arm)]
                R, P = r / max(nG, 1), s / max(nP, 1)
                row.append("%s F1 %.4f（R %.4f P %.4f, %d/%d）" % (arm, 2 * R * P / max(R + P, 1e-9), R, P, nP, nG))
            print("  %-8s %-8s %s" % (g2, lvl, "   ".join(row)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(**o)
