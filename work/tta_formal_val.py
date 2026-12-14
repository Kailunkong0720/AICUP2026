# -*- coding: utf-8 -*-
"""TTA + WBF 接進正式流程的驗證（11/21）：IR 104 張留出驗證圖，流程和 quad_refine.py val 完全相同：
  偵測 → poly_v2（門檻 THR）→ 前景裁切 fg → 殘骸 artifacts → 合併 merge_image → 重疊 fix_image → 四角模型修正 → 官方 TIoU。
  formal = 單次偵測（Codex 快取的原始遮罩 geom_val_raw.pkl，即現行流程）
  tta    = runs/IR 四視角（原圖 / 左右 / 上下 / 180°）偵測 + WBF 融合（tta_wbf_eval.fuse），其餘相同
修正模型 = 正式流程的灰階自我訓練模型（_sp、_s192sp、_s256sp 平均），iters=1、2 都算。分近拍 / 密集 / 全部。
用法：python tta_formal_val.py [tags=_sp,_s192sp,_s256sp] [src=tta|obb|obb_tta（runs/IR_obb 旋轉框模型）]
"""
import collections, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
import official_metric as Mt
from geom_fg_refine_val import poly_v2, THR, load_gt
from build_fg_refined_submission import short_side
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
from ovfix_val import fg
from tta_wbf_eval import detect, fuse, AUG


def chain(img, o0, W, H):
    f = fg(img, o0, "IR"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
    f, _ = merge_image(f, W, H); f, _ = fix_image(f)
    return [o["points"] for o in f]


def main(tags, src):
    from ultralytics import YOLO
    model = YOLO(os.path.join(HERE, "runs", "IR_obb" if src.startswith("obb") else "IR", "weights", "best.pt"))
    nets = [Q.load_net("IR", t) for t in tags]
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    thr = json.load(open(os.path.join(HERE, "thresholds.json")))["solar_panel"]
    W, H = 640, 512
    acc = collections.defaultdict(lambda: np.zeros(4))

    def add(key, polys, G):
        P = [Mt.to_poly(p) for p in polys]; Gp = [Mt.to_poly(x) for x in G]
        r, s = Mt.tiou_image(P, Gp)
        acc[key] += [r, s, len(Gp), len(P)]

    def ref(img, base, it):
        if not base:
            return base
        rs = [Q.refine(n, img, base, iters=it) for n in nets]
        return [sum(r[i] for r in rs) / len(rs) for i in range(len(base))]
    n_img = 0
    for (m, i), objs in sorted(raw.items()):
        if m != "IR":
            continue
        img = Q.imread(os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", i + ".jpg"))
        from ir_color import normalize_ir
        det_img = normalize_ir(img)
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "IR")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        kind = "dense" if short_side(o0) < 40 else "close"
        G = load_gt("IR", i)
        augs = ("orig",) if src == "obb" else ("orig", "h", "v", "hv")
        dets = [t for a in augs for t in detect(model, det_img, *AUG[a], 640)]
        o1 = [{"label": "solar_panel", "points": np.asarray(q).round(1).tolist()} for q, c in fuse(dets, len(augs), 0.55) if c >= thr]
        bf, bt = chain(img, o0, W, H), chain(img, o1, W, H)
        for it in (1, 2):
            rf, rt = ref(img, bf, it), ref(img, bt, it)
            for kk in (kind, "ALL"):
                add((kk, "formal", it), rf, G); add((kk, src, it), rt, G)
        n_img += 1
    print("IR 留出驗證圖 %d 張；修正模型 %s" % (n_img, ",".join(tags)))
    for key in sorted(acc):
        r, s, nG, nP = acc[key]
        R, P = r / nG, s / nP
        print("  %-6s %-6s iters=%d  GT %5d 預測 %5d  F1-TIoU %.4f" % (key[0], key[1], key[2], nG, nP, 2 * R * P / (R + P)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(tuple(o.get("tags", "_sp,_s192sp,_s256sp").split(",")), o.get("src", "tta"))
