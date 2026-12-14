"""Build a submission whose module polygons are snapped to the non-black foreground.

Starts from the best leaderboard submission (0.8749573).  Labels, reasons and object order are
unchanged; only `points` are replaced by the foreground-clipped outline (fg_refine.refine_image,
mode='clip', overlap='nearest', thr=20) padded by a per-image pad:
  EO                         --eo
  grey IR, close-up          --ir-close   (median panel short side >= --dense-px)
  grey IR, far/dense         --ir-dense   (median panel short side <  --dense-px)
  colour IR                  --ir-color
A negative pad keeps that image type's polygons exactly as in the base; --*-trim switches that type to
trim-only (refined ∩ original: never enlarges).
A solar_panel polygon with no foreground at all is dropped (certain false positive); hotspot / crack
polygons always keep at least their original shape.

Leaderboard history: all types at EO 0.5 / IR 1.0 -> 0.8746464 (crack +0.0127, hotspot -0.0121).
"""
import argparse, hashlib, json, math, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fg_refine import refine_image

SRC = __import__("codex_paths").AICUP
BASE = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json")


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


def poly(points):
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def short_side(objs):
    s = [min(cv2.minAreaRect(np.asarray(o["points"], np.float32))[1]) for o in objs if len(o["points"]) >= 3]
    return float(np.median(s)) if s else 0.0


def fmt(v, trim):
    return "orig" if v < 0 else f"{v:g}" + ("t" if trim else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--eo", type=float, default=0.5)
    ap.add_argument("--ir-close", type=float, default=0.5)
    ap.add_argument("--ir-dense", type=float, default=0.75)
    ap.add_argument("--ir-color", type=float, default=-1)
    ap.add_argument("--dense-px", type=float, default=40)
    ap.add_argument("--eo-trim", action="store_true")
    ap.add_argument("--ir-trim", action="store_true", help="trim-only for grey IR")
    ap.add_argument("--color-trim", action="store_true", help="trim-only for colour IR")
    ap.add_argument("--fix-reasons", action="store_true", help="fill hotspot objects that have no reason")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = (f"eo{fmt(a.eo, a.eo_trim)}_irc{fmt(a.ir_close, a.ir_trim)}_ird{fmt(a.ir_dense, a.ir_trim)}"
           f"_col{fmt(a.ir_color, a.color_trim)}{'_rsn' if a.fix_reasons else ''}{a.tag}")
    out_path = rf"D:\codextaiyang\results\submission_pv_a0257_top17_fg_{tag}.json"
    base = json.load(open(a.base, encoding="utf-8"))
    out, stats = {}, {}
    for key, objs in base.items():
        mod = key.split("/")[1]
        img = imread(os.path.join(SRC, "9_30_test_set", key.replace("/", os.sep)))
        if mod == "EO":
            kind, pad, trim = "EO", a.eo, a.eo_trim
        elif is_color(img):
            kind, pad, trim = "IR_color", a.ir_color, a.color_trim
        elif short_side(objs) < a.dense_px:
            kind, pad, trim = "IR_gray_dense", a.ir_dense, a.ir_trim
        else:
            kind, pad, trim = "IR_gray_close", a.ir_close, a.ir_trim
        st = stats.setdefault(kind, {"images": 0, "n": 0, "dropped": 0, "kept_orig": 0, "iou": [], "area_ratio": [],
                                     "pad": pad, "trim": trim})
        st["images"] += 1
        if pad < 0:
            out[key] = objs
            st["n"] += len(objs)
            continue
        ref = refine_image(img, [o["points"] for o in objs], None, thr=20, mode="clip", overlap="nearest",
                           pad=pad, trim_only=trim)
        new = []
        for o, r in zip(objs, ref):
            st["n"] += 1
            if r is None or len(r) < 3 or poly(r).area <= 0:
                if o["label"] == "solar_panel":
                    st["dropped"] += 1
                    continue
                st["kept_orig"] += 1
                new.append(o)
                continue
            p0, p1 = poly(o["points"]), poly(r)
            inter = p0.intersection(p1).area
            st["iou"].append(inter / (p0.area + p1.area - inter))
            st["area_ratio"].append(p1.area / p0.area)
            new.append(dict(o, points=r))
        out[key] = new
    # ---- fill missing hotspot reasons (5 added by the top17 swaps) with the pipeline's own rule:
    # break sentence when the paired EO image has a predicted crack, otherwise the micro-crack sentence
    if a.fix_reasons:
        HOT_BREAK = "推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。"
        HOT_MICRO = "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"
        n_fixed = 0
        for key, v in out.items():
            eo_crack = any(o["label"] == "crack" for o in out.get(key.replace("/IR/", "/EO/"), []))
            for k, o in enumerate(v):
                if o["label"] == "hotspot" and not (isinstance(o.get("reason"), str) and o["reason"].strip()):
                    v[k] = dict(o, reason=HOT_BREAK if eo_crack else HOT_MICRO)
                    n_fixed += 1
        stats["_reasons_filled"] = {"images": 0, "n": n_fixed, "dropped": 0, "kept_orig": 0, "iou": [], "area_ratio": [],
                                    "pad": None, "trim": None}
    # ---- format checks (author-kit sections 3 and 9)
    n_obj = sum(len(v) for v in out.values())
    assert set(out) == set(base) and n_obj <= 400_000
    labels = {}
    for key, v in out.items():
        assert len(v) <= 500, key
        for o in v:
            assert o["label"] in ("solar_panel", "hotspot", "crack")
            assert 2 <= len(o["points"]) <= 100
            assert all(math.isfinite(c) and abs(c) <= 1e6 for pt in o["points"] for c in pt)
            assert poly(o["points"]).area > 0
            labels[o["label"]] = labels.get(o["label"], 0) + 1
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    size = os.path.getsize(out_path)
    assert size <= 52_428_800
    summary = {"base": a.base, "output": out_path, "args": vars(a), "objects": n_obj, "labels": labels, "bytes": size,
               "sha256": hashlib.sha256(open(out_path, "rb").read()).hexdigest(),
               "per_kind": {k: {"images": s["images"], "n": s["n"], "pad": s["pad"], "trim": s["trim"],
                                "dropped": s["dropped"], "kept_orig": s["kept_orig"],
                                "median_iou_vs_base": float(np.median(s["iou"])) if s["iou"] else 1.0,
                                "median_area_ratio": float(np.median(s["area_ratio"])) if s["area_ratio"] else 1.0}
                            for k, s in stats.items()}}
    json.dump(summary, open(out_path.replace("submission_", "build_").replace(".json", "_summary.json"), "w"), indent=1)
    print(os.path.basename(out_path), "objects", n_obj, labels, "sha256", summary["sha256"][:16])
    for k, s in summary["per_kind"].items():
        print(" ", k, s)


if __name__ == "__main__":
    main()
