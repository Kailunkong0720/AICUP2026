# -*- coding: utf-8 -*-
"""把 quad_refine.py 的四角點修正套到提交檔（10/29）。
所有物件（solar_panel / hotspot / crack，都是整片面板的四邊形）各自修正；IR 偽彩色先轉灰階（ir_color.normalize_ir，同偵測流程）。
保險：修正後和原外框 IoU < IOU_MIN、或面積比超出 [AMIN, AMAX] 的保留原外框。
彩色 IR（build_fg_refined_submission.is_color，同 fg_build 的 IR_color）沒有訓練 GT 可驗證 → color=0 時不動。
閘門 gate=τ（只用在 gate_mods 指定的模態，預設 EO）：修正前後 IoU < τ（原框有明顯錯誤）才採用；EO 跨場址驗證 τ=0.97 可保護已經很準的場址。
用法：python quad_apply.py [base=FINAL_submission_ovfix.json] [out=submission_TC_quad.json] [eo=tag] [ir=tag] [it=1] [scale=1.0] [mods=EO,IR] [color=0|1] [gate=1.0] [gate_mods=EO] [gray=1|0]
（gray=0：灰階 IR 不動，例如在已修過灰階的檔上只修彩色）
keep_area=1：修正後的四邊形縮放回原外框面積（只改形狀 / 位置）。
eo= / ir= 可給逗號分隔的多個模型 tag，例如 eo=,_s192 → 128 版與 192 版四角平均（留出圖 EO 0.9783 → 0.9793、IR 0.9752 → 0.9760）。
"""
import os, sys, json, hashlib, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import quad_refine as Q
from ir_color import normalize_ir
from shapely.geometry import Polygon

IOU_MIN, AMIN, AMAX = 0.7, 0.8, 1.25


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def main(base, out, eo_tag, ir_tag, it, scale, mods, color, gate=1.0, gate_mods=("EO",), gray=True, keep_area=False):
    sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
    from build_fg_refined_submission import is_color
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    # eo / ir 可給多個 tag（逗號分隔，例如 ",_s192" = 128 版 + 192 版）→ 各模型四角平均（座標框相同，角點順序一致）
    # 也可用 '|' 分組（組內先平均、各組再等權平均），例如 eo=,_sd1|_s192,_s192sd1|_s256；沒有 '|' 時和舊行為逐位元相同
    nets = {m: Q.load_groups(m, tags) for m, tags in (("EO", eo_tag), ("IR", ir_tag)) if m in mods}
    st = collections.Counter(); ious = collections.defaultdict(list)
    for k in sorted(S):
        mod = k.split("/")[1]
        if mod not in nets or not S[k]:
            continue
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        if mod == "IR":
            if is_color(img):
                st[("IR_color", "images")] += 1
                if not color:
                    continue
            elif not gray:
                continue
            img = normalize_ir(img)
        src = [np.asarray(o["points"], np.float64) for o in S[k]]
        ref = Q.refine_groups(nets[mod], img, src, iters=it)
        new = []
        for o, a, b in zip(S[k], src, ref):
            b = Q.scale_poly(b, scale)
            if keep_area:          # 只取修正後的形狀 / 位置，面積縮放回原框（原框大小已用排行榜調好時）
                b = Q.scale_poly(b, float(np.sqrt(P(a).area / max(P(b).area, 1e-9))))
            A, B = P(a), P(b)
            i = A.intersection(B).area; iou = i / (A.area + B.area - i + 1e-9)
            ok = B.is_valid and B.area > 0 and iou >= IOU_MIN and AMIN <= B.area / max(A.area, 1e-9) <= AMAX
            if ok and mod in gate_mods and iou >= gate:
                ok = False; st[(mod, "gated")] += 1
            st[(mod, "refined" if ok else "kept")] += 1
            if ok:
                ious[mod].append(iou)
                new.append(dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in b]))
            else:
                new.append(o)
        S[k] = new
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("四角點修正：%s；和原外框 IoU 平均 %s → %s（SHA-256 %s）" % (
        dict(st), {m: round(float(np.mean(v)), 4) for m, v in ious.items()}, out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()[:16]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_ovfix.json"), o.get("out", "submission_TC_quad.json"), o.get("eo", ""), o.get("ir", ""),
         int(o.get("it", 1)), float(o.get("scale", 1.0)), o.get("mods", "EO,IR").split(","), o.get("color", "0") == "1",
         float(o.get("gate", 1.0)), tuple(o.get("gate_mods", "EO").split(",")), o.get("gray", "1") == "1",
         o.get("keep_area", "0") == "1")
