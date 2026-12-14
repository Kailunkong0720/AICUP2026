# -*- coding: utf-8 -*-
"""文字分數研究用縮圖表（10/27）：把指定 hotspot 面板（含周圍 30% 範圍）切出、放大，排成一張圖目視判斷型態。
group=close：灰階近拍（< 60 片面板）、目前用隱裂句的 hotspot；group=train_diode：訓練集二極體類 hotspot（對照）
用法：python text_sheet.py group=close out=tools/text_close.jpg
"""
import json, os, sys, glob
import numpy as np
import cv2
from official_metric import root_cause_category

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def crop(img, pts, ctx=0.3, size=(150, 150)):
    p = np.array(pts, float); x0, y0 = p.min(0); x1, y1 = p.max(0)
    w, h = x1 - x0, y1 - y0
    X0, Y0 = int(max(0, x0 - ctx * w)), int(max(0, y0 - ctx * h))
    X1, Y1 = int(min(img.shape[1], x1 + ctx * w)), int(min(img.shape[0], y1 + ctx * h))
    c = img[Y0:Y1, X0:X1].copy()
    q = (p - [X0, Y0]).astype(np.int32)
    s = min(size[0] / max(c.shape[1], 1), size[1] / max(c.shape[0], 1))
    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    cv2.polylines(c, [(q * s).astype(np.int32)], True, (0, 255, 0), 1)
    out = np.zeros((size[1], size[0], 3), np.uint8); out[:c.shape[0], :c.shape[1]] = c
    return out


def items_close():
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_col0.5t_gadq.json"), encoding="utf-8"))
    R = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    out = []
    for k, v in sorted(S.items()):
        if "/IR/" not in k or any(o.get("color") for o in d.get(k, [])):
            continue
        n = sum(1 for o in v if o["label"] in ("solar_panel", "hotspot"))
        if n >= 60:
            continue
        for i, o in enumerate(v):
            if o["label"] == "hotspot" and o.get("reason") == R["hotspot_eo_ok"]:
                out.append((os.path.join(ROOT, "9_30_test_set", *k.split("/")), o["points"], "%s o%d n%d" % (k.split("/")[-1][5:-4], i, n)))
    return out


def items_train(cat):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "9_16_train_set", "train", "IR", "label", "*.json"))):
        j = json.load(open(f, encoding="utf-8"))
        for s in j["shapes"]:
            if s["label"] == "hotspot" and root_cause_category("hotspot", s.get("reason")) == cat:
                img = os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", os.path.basename(f)[:-5] + ".jpg")
                out.append((img, s["points"], os.path.basename(f)[6:-5]))
    return out[::max(1, len(out) // 24)][:24]


def main(group, out):
    its = items_close() if group == "close" else items_train(group.replace("train_", "hot_"))
    tiles = []
    for path, pts, lab in its:
        if not os.path.exists(path):
            alt = glob.glob(os.path.splitext(path)[0] + ".*")
            path = alt[0] if alt else path
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)   # 中文路徑不能用 cv2.imread
        t = crop(img, pts)
        cv2.putText(t, lab, (2, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
        tiles.append(t)
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imencode(".jpg", sheet)[1].tofile(os.path.join(HERE, out))      # cv2.imwrite 也不支援中文路徑
    print("%d 片 → %s" % (len(its), out))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("group", "close"), o.get("out", "tools/text_close.jpg"))
