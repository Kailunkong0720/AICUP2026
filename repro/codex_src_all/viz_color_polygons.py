"""Zoomed view of colour IR panels: base polygon (green), clip+pad0.5 (cyan), clip+pad1.0 (red)."""
import json, os, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fg_refine import refine_image

SRC = __import__("codex_paths").AICUP
BEST = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "submission_pv_a0257_top17_fg_eo0.5_irc0.5_irdorig_colorig.json")
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "uncovered_fg", "color_zoom.png")
Z = 8


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


sub = json.load(open(BEST, encoding="utf-8"))
tiles = []
for name, (x0, y0) in [("test_598", (300, 200)), ("test_001", (250, 200)), ("test_290", (400, 150))]:
    key = f"test/IR/image/{name}.jpg"
    img = imread(os.path.join(SRC, "9_30_test_set", "test", "IR", "image", name + ".jpg"))
    objs = sub[key]
    polys = [o["points"] for o in objs]
    r05 = refine_image(img, polys, None, thr=20, mode="clip", overlap="nearest", pad=0.5)
    r10 = refine_image(img, polys, None, thr=20, mode="clip", overlap="nearest", pad=1.0)
    w, h = 90, 70
    crop = cv2.resize(img[y0:y0 + h, x0:x0 + w], (w * Z, h * Z), interpolation=cv2.INTER_NEAREST)
    for plist, col in ((polys, (0, 255, 0)), (r05, (255, 255, 0)), (r10, (0, 0, 255))):
        for p in plist:
            if p is None:
                continue
            q = (np.asarray(p, np.float64) - [x0, y0]) * Z
            cv2.polylines(crop, [np.round(q).astype(np.int32)], True, col, 1, cv2.LINE_AA)
    cv2.putText(crop, name, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    tiles.append(crop)
cv2.imwrite(OUT, np.hstack(tiles))
print(OUT)
