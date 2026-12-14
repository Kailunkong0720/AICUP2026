# -*- coding: utf-8 -*-
"""灰階 IR 面板外框的網格修補（10/29，以 Private 為主）。

問題：3 長排、小面板的遠拍場地，排的下半段對比低，偵測外框黏連（一框 2～4 片）、形狀怪、或整段漏抓。
高解析度 / 切塊重新偵測反而更差（ir_fix_probe.py）→ 改用幾何網格：同一區塊（前景連通區域）裡面板等大規則排列。
每個區塊：
  1. minAreaRect 定出區塊軸向；用區塊內「正常」外框（面積在中位數 0.6～1.5 倍、矩形度 ≥ 0.85）估欄寬 / 列高
  2. 欄數 = round(寬 / 欄寬)、列數 = round(長 / 列高)；偏差 > 15% 不處理
  3. 等分成格子；正常外框和最佳格子 IoU 中位數 < 0.75 → 格子不吻合，不處理
  4. 已和某格 IoU ≥ 0.5 的外框保留原樣；剩下的 solar_panel 外框若 ≥ 60% 落在「空格子」裡 → 視為黏連 / 怪形狀，拿掉
     空格子（無外框 IoU ≥ 0.5）前景覆蓋 ≥ 80% 且和保留外框重疊 < 30% → 補上格子
  hotspot / crack 一律不動。
用法：python ir_grid_fix.py val [groups=G06,G08,G09,G12,G02] [seed=0]   訓練集：標註故意黏連 / 刪除後還原，官方 TIoU 比較
      python ir_grid_fix.py test [out=...]                             套到最終檔的灰階 IR
"""
import json, os, sys, glob, csv, random
import numpy as np
import cv2
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def P(p):
    p = np.asarray(p, np.float64)
    if len(p) == 2:
        (x1, y1), (x2, y2) = p
        p = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def iou(a, b):
    i = a.intersection(b).area
    u = a.area + b.area - i
    return i / u if u > 0 else 0.0


def blocks(gray):
    m = (gray > 20).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    return [(lab == i) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 400]


def grid_cells(bmask, good):
    """回傳 (格子多邊形清單, 資訊)；不吻合回傳 (None, 原因)。"""
    cnt = cv2.findContours(bmask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    (cx, cy), (w, h), ang = cv2.minAreaRect(max(cnt, key=cv2.contourArea))
    # 防護 1（10/29，test_194）：區塊要接近矩形；L 形 / 被影像邊緣斜切的區塊等分後格子會斜跨面板
    if bmask.sum() < 0.85 * w * h:
        return None, "區塊不夠方"
    t = np.radians(ang); ux, uy = np.cos(t), np.sin(t); vx, vy = -np.sin(t), np.cos(t)
    pw, ph = [], []
    for q in good:
        xy = np.asarray(q.exterior.coords)
        u = (xy[:, 0] - cx) * ux + (xy[:, 1] - cy) * uy; v = (xy[:, 0] - cx) * vx + (xy[:, 1] - cy) * vy
        pw.append(u.max() - u.min()); ph.append(v.max() - v.min())
    if len(pw) < 4:
        return None, "正常外框太少"
    pu, pv = float(np.median(pw)), float(np.median(ph))
    nc, nr = max(1, round(w / pu)), max(1, round(h / pv))
    if abs(nc * pu - w) > 0.15 * w or abs(nr * pv - h) > 0.15 * h:
        return None, "尺寸不整除"
    # 防護 2：至少 6 格（近拍少數大面板不適合硬切網格）
    if nc * nr < 6:
        return None, "格子太少"
    cells = []
    for i in range(nc):
        for j in range(nr):
            u0, u1 = -w / 2 + i * w / nc, -w / 2 + (i + 1) * w / nc
            v0, v1 = -h / 2 + j * h / nr, -h / 2 + (j + 1) * h / nr
            pts = [(cx + u * ux + v * vx, cy + u * uy + v * vy) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
            cells.append(Polygon(pts))
    fit = float(np.median([max(iou(q, c) for c in cells) for q in good]))
    if fit < 0.75:
        return None, "格子不吻合 %.2f" % fit
    return cells, "ok %dx%d fit %.2f" % (nc, nr, fit)


def repair(objs, gray):
    """objs：[{"label", "points"}]（同一張圖）→ (新 objs, 統計)。只動 solar_panel。"""
    polys = [P(o["points"]) for o in objs]
    areas = np.array([q.area for q in polys]); med = float(np.median(areas)) if len(areas) else 0
    cnt = {"blocks": 0, "removed": 0, "added": 0}
    if len(polys) < 8:
        return objs, cnt
    remove, add = set(), []
    for bm in blocks(gray):
        inside = []
        for i, q in enumerate(polys):
            c = q.representative_point()
            x, y = int(round(c.x)), int(round(c.y))
            if 0 <= y < bm.shape[0] and 0 <= x < bm.shape[1] and bm[y, x]:
                inside.append(i)
        good = [polys[i] for i in inside if 0.6 * med <= areas[i] <= 1.5 * med and
                polys[i].area / max(polys[i].minimum_rotated_rectangle.area, 1e-6) >= 0.85]
        cells, info = grid_cells(bm, good)
        if cells is None:
            continue
        cnt["blocks"] += 1
        best = {i: max(range(len(cells)), key=lambda c: iou(polys[i], cells[c])) for i in inside}
        covered = {best[i] for i in inside if iou(polys[i], cells[best[i]]) >= 0.5}
        empty = [c for c in range(len(cells)) if c not in covered]
        for i in inside:
            if objs[i]["label"] != "solar_panel" or iou(polys[i], cells[best[i]]) >= 0.5:
                continue
            inter = sum(polys[i].intersection(cells[c]).area for c in empty)
            if inter >= 0.6 * polys[i].area:
                remove.add(i)
        kept = [polys[i] for i in inside if i not in remove]
        for c in empty:
            cell = cells[c]
            x0, y0, x1, y1 = [int(round(v)) for v in cell.bounds]
            msk = np.zeros(bm.shape, np.uint8)
            cv2.fillPoly(msk, [np.array(cell.exterior.coords, np.int32)], 1)
            fg = (bm & (msk > 0)).sum() / max(msk.sum(), 1)
            if fg >= 0.8 and all(cell.intersection(k).area < 0.3 * cell.area for k in kept):
                add.append(cell)
    out = [o for i, o in enumerate(objs) if i not in remove]
    out += [{"label": "solar_panel", "points": [[round(x, 1), round(y, 1)] for x, y in list(c.exterior.coords)[:-1]]} for c in add]
    cnt["removed"], cnt["added"] = len(remove), len(add)
    return out, cnt


def tiou(pred, gt):
    import official_metric as M
    r, s = M.tiou_image([M.to_poly(o["points"]) for o in pred], [M.to_poly(o["points"]) for o in gt])
    R, Pp = r / max(len(gt), 1), s / max(len(pred), 1)
    return 2 * R * Pp / (R + Pp) if R + Pp else 0.0


def corrupt(gt, rng, merge=0.12, drop=0.08):
    """標註面板：隨機把相鄰兩～三片併成一個外框（外接矩形），再隨機刪掉一些 → 模擬黏連與漏抓。"""
    polys = [P(s["points"]) for s in gt]
    used, out = set(), []
    idx = list(range(len(gt))); rng.shuffle(idx)
    for i in idx:
        if i in used:
            continue
        if rng.random() < merge:
            nb = [j for j in range(len(gt)) if j not in used and j != i and polys[i].distance(polys[j]) < 3]
            if nb:
                grp = [i] + rng.sample(nb, min(len(nb), rng.choice([1, 2])))
                u = polys[grp[0]]
                for j in grp[1:]:
                    u = u.union(polys[j])
                used.update(grp)
                out.append({"label": "solar_panel", "points": [list(map(float, p)) for p in list(u.minimum_rotated_rectangle.exterior.coords)[:-1]]})
                continue
        used.add(i)
        if rng.random() < drop:
            continue
        out.append({"label": "solar_panel", "points": gt[i]["points"]})
    return out


def run_val(groups, seed):
    rng = random.Random(seed)
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    res = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "9_16_train_set", "train", "IR", "label", "*.json"))):
        i = os.path.basename(f)[:-5]
        if grp.get(i) not in groups:
            continue
        gt = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        gt = [{"label": "solar_panel", "points": s["points"]} for s in gt]
        if len(gt) < 20:
            continue
        g = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", i + ".jpg"), np.uint8), 0)
        clean_fix, c0 = repair(gt, g)
        bad = corrupt(gt, rng)
        bad_fix, c1 = repair(bad, g)
        r = res.setdefault(grp[i], [])
        r.append((tiou(gt, gt), tiou(clean_fix, gt), tiou(bad, gt), tiou(bad_fix, gt), c1["blocks"], c1["removed"], c1["added"]))
    print("%-5s %4s %10s %10s %10s %8s" % ("場地", "張數", "標註→修補", "損壞", "損壞→修補", "格子區塊"))
    for g, r in sorted(res.items()):
        a = np.array(r)
        print("%-5s %4d %10.4f %10.4f %10.4f %8.1f（拿掉 %.1f、補 %.1f）" % (g, len(a), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean(),
                                                                a[:, 4].mean(), a[:, 5].mean(), a[:, 6].mean()))


def run_test(base, out):
    import hashlib
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    tot = {"close": [0, 0, 0, 0], "dense": [0, 0, 0, 0]}; changed = []
    for k in sorted(S):
        if "/IR/" not in k or any(o.get("color") for o in d.get(k, [])):
            continue
        g = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 0)
        pan = [o for o in S[k] if o["label"] in ("solar_panel", "hotspot")]
        grp = "dense" if len(pan) >= 60 else "close"
        new, c = repair(S[k], g)
        t = tot[grp]; t[0] += 1; t[1] += c["blocks"]; t[2] += c["removed"]; t[3] += c["added"]
        if c["removed"] or c["added"]:
            S[k] = new; changed.append((k.split("/")[-1][:-4], grp, c["removed"], c["added"]))
    for o in [o for v in S.values() for o in v]:
        assert o["label"] in ("solar_panel", "hotspot", "crack") and len(o["points"]) >= 3
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest().upper()
    for gname, (n, b, r, a) in tot.items():
        print("%s：%d 張、格子吻合區塊 %d、拿掉 %d、補 %d" % (gname, n, b, r, a))
    print("有改動的圖 %d 張（近拍 %d、密集 %d）→ %s（SHA-256 %s…%s）" % (
        len(changed), sum(c[1] == "close" for c in changed), sum(c[1] == "dense" for c in changed), out, sha[:8], sha[-4:]))
    for c in sorted(changed, key=lambda c: -(c[2] + c[3]))[:20]:
        print("   ", c)
    json.dump(changed, open(os.path.join(HERE, "ir_grid_changes.json"), "w"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        run_val(o.get("groups", "G06,G08,G09,G12,G02").split(","), int(o.get("seed", 0)))
    else:
        run_test(o.get("base", "FINAL_submission_fg_strip_or_dense_trk_cf552.json"), o.get("out", "submission_TC_irgrid.json"))
