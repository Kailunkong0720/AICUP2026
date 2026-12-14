# -*- coding: utf-8 -*-
"""[fork-2] 彩色候選換片的目視檢查表（11/25 晚，主線交辦；只用 CPU、只讀共用檔）。
輸入：候選檔 + 基準檔（預設 FINAL_submission_AUTO_OBBT_EOP.json）。
找出彩色 IR 影像中「同一片面板（外框 IoU ≥ 0.5 配對）hotspot 標籤不同」的面板：
  換出 = 基準是 hotspot、候選不是；換進 = 候選是 hotspot、基準不是（另列沒配到的物件）。
每片切兩張原圖（9_30_test_set 的偽彩色 RGB）並排：左 = 外擴 30%（看面板內部），右 = 外擴 200%（看和鄰片比亮不亮），
長邊垂直拉正；中間細框 = 面板本體（換出紅框、換進綠框）。每格左上角標「序號 影像名 #物件序號」。
輸出（work/fork2_sheets/）：<tag>_out.jpg、<tag>_in.jpg、<tag>_list.csv（序號對照，供逐片寫判讀）
用法：python fork2_swap_sheet.py cand=<候選檔> [base=FINAL_submission_AUTO_OBBT_EOP.json] [tag=名稱] [cols=5]
"""
import csv, json, os, sys
import cv2
import numpy as np
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "fork2_sheets")
W, H_ = 112, 168


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def iou(a, b):
    if not a.intersects(b):
        return 0.0
    i = a.intersection(b).area
    return i / (a.area + b.area - i + 1e-9)


def warp(img, pts, mg, color):
    rect = cv2.minAreaRect(np.asarray(pts, np.float32))
    big = (rect[0], (rect[1][0] * (1 + mg), rect[1][1] * (1 + mg)), rect[2])
    box = cv2.boxPoints(big); c = box.mean(0)
    box = box[np.argsort(np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0]))]
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, -1, axis=0)
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H_ - 1], [0, H_ - 1]])
    M = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
    im = cv2.warpPerspective(img, M, (W, H_), flags=cv2.INTER_LINEAR)
    inner = cv2.perspectiveTransform(cv2.boxPoints(rect)[None].astype(np.float32), M)[0]
    cv2.polylines(im, [inner.astype(np.int32)], True, color, 1)
    return im


def tile(img, pts, n, name, i, color):
    t = np.concatenate([warp(img, pts, 0.3, color), np.full((H_, 4, 3), 40, np.uint8), warp(img, pts, 2.0, color)], 1)
    t = cv2.copyMakeBorder(t, 18, 2, 2, 2, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(t, "%d %s #%d" % (n, name, i), (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return t


def grid(tiles, cols):
    if not tiles:
        return None
    h, w = tiles[0].shape[:2]
    while len(tiles) % cols:
        tiles.append(np.zeros((h, w, 3), np.uint8))
    return np.concatenate([np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)], 0)


def main(cand, base, tag, cols):
    os.makedirs(OUT, exist_ok=True)
    L = lambda p: json.load(open(p if os.path.isabs(p) else os.path.join(ROOT, p), encoding="utf-8"))
    S0, S1 = L(base), L(cand)
    T = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    color_imgs = sorted(k for k in T if any(o.get("color") for o in T[k]))
    rows = {"換出": [], "換進": []}; unmatched = 0
    for k in color_imgs:
        A = [(i, o) for i, o in enumerate(S0.get(k, [])) if o["label"] in ("solar_panel", "hotspot")]
        B = [(i, o) for i, o in enumerate(S1.get(k, [])) if o["label"] in ("solar_panel", "hotspot")]
        if [o["label"] for _, o in A] == [o["label"] for _, o in B] and len(A) == len(B):
            continue
        PB = [poly(o["points"]) for _, o in B]; used = set()
        for ia, oa in A:
            pa = poly(oa["points"])
            best = max(((iou(pa, pb), jb) for jb, pb in enumerate(PB) if jb not in used), default=(0, -1))
            if best[0] < 0.5:
                unmatched += oa["label"] == "hotspot"; continue
            used.add(best[1]); ib, ob = B[best[1]]
            if oa["label"] == "hotspot" and ob["label"] != "hotspot":
                rows["換出"].append((k, ia, oa["points"]))
            elif oa["label"] != "hotspot" and ob["label"] == "hotspot":
                rows["換進"].append((k, ib, ob["points"]))
        unmatched += sum(1 for jb, (ib, ob) in enumerate(B) if jb not in used and ob["label"] == "hotspot")
    with open(os.path.join(OUT, "%s_list.csv" % tag), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh); w.writerow(["序號", "動作", "影像", "物件序號", "判讀（真/假/不確定）", "備註"])
        n = 0
        for act, color in (("換出", (0, 0, 255)), ("換進", (0, 255, 0))):
            tiles = []
            for k, i, pts in rows[act]:
                n += 1
                img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
                name = os.path.splitext(os.path.basename(k))[0].replace("test_", "")
                tiles.append(tile(img, pts, n, name, i, color))
                w.writerow([n, act, k, i, "", ""])
            g = grid(tiles, cols)
            if g is not None:
                # 路徑有中文：cv2.imwrite 在 Windows 會靜默失敗 → imencode + tofile
                cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
                    os.path.join(OUT, "%s_%s.jpg" % (tag, "out" if act == "換出" else "in")))
    print("%s：換出 %d、換進 %d、未配對 hotspot %d → %s" % (tag, len(rows["換出"]), len(rows["換進"]), unmatched, OUT))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    c = o["cand"]
    main(c, o.get("base", "FINAL_submission_AUTO_OBBT_EOP.json"), o.get("tag", os.path.splitext(os.path.basename(c))[0]), int(o.get("cols", 5)))
