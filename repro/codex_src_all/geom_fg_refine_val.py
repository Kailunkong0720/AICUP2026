"""Validate foreground-guided polygon refinement on the 104 held-out val_ids images.

Models: C:\\AICUP_太陽面板\\work\\runs\\IR and runs\\EO (both trained on the random split that
holds out val_ids.txt).  Baseline polygons are produced exactly like the production pipeline
(infer.py to_polygon_v2: IR min-area rect x1.02, EO convex hull; panel conf >= 0.65, crack >= 0.5).
All module labels are merged so the comparison isolates geometry.

usage: python geom_fg_refine_val.py [infer]   (infer: rerun YOLO and refresh the cache)
"""
import json, os, pickle, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fg_refine import refine_image
from tiou_metric import f1_single_class

SRC = __import__("codex_paths").AICUP
WORK = os.path.join(SRC, "work")
CACHE = __import__("os").path.join(__import__("codex_paths").CODEX, "cache", "geom_val_raw.pkl")
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "geom_fg_refine_val.json")
IMGSZ = {"EO": 1280, "IR": 640}
THR = {"solar_panel": 0.65, "crack": 0.5, "hotspot": 0.65}


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def poly_v2(xy, mod):
    xy = np.asarray(xy, np.float32)
    if len(xy) < 3:
        return None
    if mod == "IR":
        p = cv2.boxPoints(cv2.minAreaRect(xy))
        s = 1.02
    else:
        p = cv2.convexHull(xy).reshape(-1, 2)
        p = p if len(p) <= 100 else p[:: int(np.ceil(len(p) / 100))]
        s = 1.0
        if len(p) < 3:
            p = cv2.boxPoints(cv2.minAreaRect(xy))
    c = p.mean(0)
    p = c + (p - c) * s
    return [[float(x), float(y)] for x, y in p]


def infer():
    from ultralytics import YOLO
    ids = open(os.path.join(WORK, "val_ids.txt")).read().split()
    names = {"EO": ["solar_panel", "crack"], "IR": ["solar_panel", "hotspot"]}
    raw = {}
    for mod in ("IR", "EO"):
        model = YOLO(os.path.join(WORK, "runs", mod, "weights", "best.pt"))
        for i in ids:
            img = imread(os.path.join(SRC, "9_16_train_set", "train", mod, "image", i + ".jpg"))
            r = model.predict(img, imgsz=IMGSZ[mod], conf=0.05, iou=0.6, max_det=300, retina_masks=True,
                              verbose=False)[0]
            objs = []
            if r.masks is not None:
                for xy, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    objs.append({"label": names[mod][int(k)], "conf": float(c), "xy": np.asarray(xy, np.float32)})
            raw[(mod, i)] = objs
        print(mod, "inferred", len(ids), flush=True)
    pickle.dump(raw, open(CACHE, "wb"))
    return raw


def load_gt(mod, i):
    d = json.load(open(os.path.join(SRC, "9_16_train_set", "train", mod, "label", i + ".json"), encoding="utf-8"))
    return [s["points"] for s in d["shapes"]]


def evaluate(raw, variant, **kw):
    res = {}
    for mod in ("IR", "EO"):
        pred, gt = {}, {}
        for (m, i), objs in raw.items():
            if m != mod:
                continue
            keep = [o for o in objs if o["conf"] >= THR[o["label"]]]
            polys = [poly_v2(o["xy"], mod) for o in keep]
            confs = [o["conf"] for o in keep]
            ok = [k for k, p in enumerate(polys) if p is not None]
            polys, confs = [polys[k] for k in ok], [confs[k] for k in ok]
            if variant != "base":
                img = imread(os.path.join(SRC, "9_16_train_set", "train", mod, "image", i + ".jpg"))
                ref = refine_image(img, polys, confs, mode=variant, **kw)
                polys = [p for p in ref if p is not None]
            pred[i] = polys
            gt[i] = load_gt(mod, i)
        f1, R, P, nP, nG = f1_single_class(pred, gt)
        res[mod] = {"F1": round(f1, 4), "R": round(R, 4), "P": round(P, 4), "nP": nP, "nG": nG}
    return res


def main():
    raw = infer() if (len(sys.argv) > 1 and sys.argv[1] == "infer") or not os.path.exists(CACHE) \
        else pickle.load(open(CACHE, "rb"))
    runs = [("base", {})] + [("clip", dict(thr=20, pad=p, overlap="nearest", shape=s))
                             for s in ("hull", "quad") for p in (0.25, 0.5, 0.75, 1.0)]
    out = []
    for v, kw in runs:
        r = evaluate(raw, v, **kw)
        out.append({"variant": v, **kw, **{f"{m}_{k}": x for m, d in r.items() for k, x in d.items()}})
        print(f"{v:10s} {kw}  IR F1 {r['IR']['F1']:.4f} (R {r['IR']['R']:.4f} P {r['IR']['P']:.4f} n {r['IR']['nP']}/{r['IR']['nG']})"
              f" | EO F1 {r['EO']['F1']:.4f} (R {r['EO']['R']:.4f} P {r['EO']['P']:.4f} n {r['EO']['nP']}/{r['EO']['nG']})",
              flush=True)
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
