# -*- coding: utf-8 -*-
"""EO 沒看過場景的 OBB 驗證（11/19）：分割（現行做法）vs 旋轉框（YOLO11-OBB），兩者都是 YOLO11m、1280、同一切分
（訓練 = 除 G01、G07 以外的 EO 700 張；留出 = G01 + G07 346 張）。和 g0107_eval.py（IR）相同做法，參數換成 EO 正式流程：
偵測（imgsz 1280、門檻 THR）→ 外框（分割：凸包 poly_v2 EO；OBB：直接四角）→ 前景裁切 fg（EO pad 0.5）→ 殘骸 → 合併（1920×1080）
→ 重疊 → 四角修正（正式 EO _sp、_s192sp、_s256sp 三模型平均，1 次）→ 官方 TIoU。
EO 的 crack 框也是整片面板（裂痕面板標 crack、不另標 solar_panel）→ 外框幾何把兩種標籤合併計算（同 quad_refine val）。
分組：陣列傾斜 > 25°（GT 正常框長邊方向的圓形中位）/ 其他；另外分 G01、G07。
注意：四角修正模型訓練時看過 G01 / G07（refined 兩邊都偏樂觀，但同一個修正模型，相對比較仍公平）。
用法：python eo_g0107_eval.py [seg=EO_g0107_seg] [obb=EO_g0107_obb] [dump=eo_g0107_dump.pkl（每張圖兩邊修正後的框 + GT，給逐張選擇規則分析）]
"""
import collections, csv, os, pickle, sys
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
from split_doubles import long_angle, circ_median
from shapely.geometry import Polygon

NAMES = {0: "solar_panel", 1: "crack"}


def detect(model, img, obb):
    r = model.predict(img, imgsz=1280, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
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
            p = poly_v2(xy, "EO")
            if c >= THR[lab] and p:
                out.append({"label": lab, "points": p})
    return out


def chain(img, o0):
    f = fg(img, o0, "EO"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
    f, _ = merge_image(f, 1920, 1080); f, _ = fix_image(f)
    return [o["points"] for o in f]


def main(seg_run, obb_run, dump=None):
    from ultralytics import YOLO
    models = {"seg": YOLO(os.path.join(HERE, "runs", seg_run, "weights", "best.pt")),
              "obb": YOLO(os.path.join(HERE, "runs", obb_run, "weights", "best.pt"))}
    nets = [Q.load_net("EO", t) for t in ("_sp", "_s192sp", "_s256sp")]
    grp = {}
    for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8")):
        v = list(r.values()); grp[v[0]] = v[1]
    names = [l.strip().split("/")[-1][:-4] for l in open(os.path.join(HERE, "datasets_all", "EO", "g0107_val.txt")) if l.strip()]
    acc = collections.defaultdict(lambda: np.zeros(4)); cnt = collections.Counter(); D = {}
    for n, i in enumerate(names):
        img = Q.imread(os.path.join(ROOT, "9_16_train_set", "train", "EO", "image", i + ".jpg"))
        G = load_gt("EO", i)
        GP = [Polygon(g).buffer(0) for g in G if len(g) == 4]
        GP = [p for p in GP if p.area > 0 and p.area / p.minimum_rotated_rectangle.area >= 0.9]
        t = circ_median([long_angle(p) for p in GP]) % 90 if len(GP) >= 2 else 0
        tg = "tilted" if min(t, 90 - t) > 25 else "upright"
        cnt[tg] += 1; cnt[grp.get(i, "?")] += 1
        for arm, model in models.items():
            o0 = detect(model, img, arm == "obb")
            raw = [o["points"] for o in o0]
            ch = chain(img, o0)
            if ch:
                rs = [Q.refine(net, img, ch, iters=1) for net in nets]
                rf = [sum(r[k] for r in rs) / len(rs) for k in range(len(ch))]
            else:
                rf = []
            Gp = [Mt.to_poly(g) for g in G]
            D.setdefault(i, {"G": G, "tilt": tg, "grp": grp.get(i, "?")})[arm] = [np.asarray(p, float).tolist() for p in rf]
            for lvl, polys in (("raw", raw), ("chain", ch), ("refined", rf)):
                P = [Mt.to_poly(p) for p in polys]
                r, s = Mt.tiou_image(P, Gp)
                for g2 in (tg, grp.get(i, "?"), "all"):
                    acc[(g2, lvl, arm)] += [r, s, len(Gp), len(P)]
        if (n + 1) % 50 == 0:
            print("  %d / %d" % (n + 1, len(names)), flush=True)
    if dump:
        pickle.dump(D, open(os.path.join(HERE, dump), "wb"))
    print("EO 留出 G01 + G07：%d 張（%s）" % (len(names), dict(cnt)))
    for g2 in ("tilted", "upright", "G01", "G07", "all"):
        for lvl in ("raw", "chain", "refined"):
            row = []
            for arm in ("seg", "obb"):
                r, s, nG, nP = acc[(g2, lvl, arm)]
                R, P = r / max(nG, 1), s / max(nP, 1)
                row.append("%s F1 %.4f（R %.4f P %.4f, %d/%d）" % (arm, 2 * R * P / max(R + P, 1e-9), R, P, nP, nG))
            print("  %-8s %-8s %s" % (g2, lvl, "   ".join(row)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("seg", "EO_g0107_seg"), o.get("obb", "EO_g0107_obb"), o.get("dump"))
