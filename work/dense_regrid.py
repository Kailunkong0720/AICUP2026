# -*- coding: utf-8 -*-
"""灰階密集圖外框修補第二版（11/5，只影響 Private）。
private_review.py 找到：ir_grid_fix 修不到的錯誤仍在 —— 整排陣列幾乎沒框（test_590，該區塊正常框 < 4 片所以放棄）、
陣列下半段亂框（test_550 等，透視下等分矩形格子對不齊，或外框和格子 IoU 不夠就留著）。
改進：
  1. 區塊的四個角（而非最小外接矩形）內插出格子 → 可處理透視。
  2. 格子數由同張圖「所有區塊」的正常外框估面板大小；區塊自己正常框太少時，從同圖吻合區塊借用（尺寸差 < 10%，同樣 nc×nr）。
  3. 形狀正常的框（矩形度 ≥ 0.85、面積 0.6～1.5 倍格子）與 hotspot / crack → 保留原樣，一個點都不動；
     只拿掉形狀歪或大小離群的 solar_panel（第一版也拿掉和格子對不齊的框，真實預測上反而變差）。
  4. 保留框覆蓋 < 30%、前景 ≥ 80% 的格子 → 補上，再用四角點模型修到真正的面板邊界。
用法：
  python dense_regrid.py val    G02：標註故意損壞（黏連、亂切、整區塊刪除）→ 修補，官方 TIoU；乾淨標註應不變；補框用沒看過 G02 的修正模型
  python dense_regrid.py test [base=FINAL_submission_quadENS3.json] [out=submission_TC_regrid.json] [refine=,_s192]
"""
import json, os, sys, glob, csv, random, hashlib, collections
import numpy as np
import cv2
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def iou(a, b):
    if not a.intersects(b):
        return 0.0
    i = a.intersection(b).area
    return i / (a.area + b.area - i + 1e-9)


def rectness(q):
    return q.area / max(q.minimum_rotated_rectangle.area, 1e-6)


def blocks(gray):
    m = (gray > 20).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 400:
            continue
        bm = (lab == i).astype(np.uint8)
        c = max(cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        if st[i, cv2.CC_STAT_AREA] < 0.85 * w * h:      # 區塊要接近矩形（L 形 / 被影像切掉的不處理）
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + bw >= gray.shape[1] - 1 or y + bh >= gray.shape[0] - 1:
            continue
        hull = cv2.convexHull(c)
        lo, hi, q = 0.0, 60.0, None
        for _ in range(30):
            e = (lo + hi) / 2
            a = cv2.approxPolyDP(hull, e, True)
            if len(a) > 4:
                lo = e
            else:
                hi = e
                if len(a) == 4:
                    q = a
        if q is None:
            continue
        q = q.reshape(-1, 2).astype(np.float64)
        ctr = q.mean(0); q = q[np.argsort(np.arctan2(q[:, 1] - ctr[1], q[:, 0] - ctr[0]))]     # 依角度排序（順時針，影像座標）
        q = np.roll(q, -int(np.argmin(q.sum(1))), 0)                                            # 左上開始：TL, TR, BR, BL
        out.append(dict(mask=bm > 0, quad=q, w=float((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2),
                        h=float((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)))
    return out


def cells_of(b, nc, nr):
    TL, TR, BR, BL = b["quad"]

    def pt(s, t):
        return (1 - t) * ((1 - s) * TL + s * TR) + t * ((1 - s) * BL + s * BR)
    return [Polygon([pt(i / nc, j / nr), pt((i + 1) / nc, j / nr), pt((i + 1) / nc, (j + 1) / nr), pt(i / nc, (j + 1) / nr)])
            for i in range(nc) for j in range(nr)]


def repair(objs, gray, refine_fn=None):
    """回傳 (新 objs, 統計)。沒問題的框完全不動。"""
    Q = [P(o["points"]) for o in objs]
    cnt = collections.Counter()
    if len(Q) < 8:
        return objs, cnt
    A = np.array([q.area for q in Q]); med = float(np.median(A))
    B = blocks(gray)
    normal = [i for i, q in enumerate(Q) if .6 * med <= A[i] <= 1.5 * med and rectness(q) >= .85]
    if len(normal) < 8 or not B:
        return objs, cnt
    # 全圖正常框的邊長（短、長）→ 用區塊軸向決定 nc、nr
    side = []
    for i in normal:
        (_, _), (w, h), _ = cv2.minAreaRect(np.asarray(objs[i]["points"], np.float32))
        side.append(sorted((w, h)))
    su, sv = np.median(side, 0)
    plans = []
    for b in B:
        fits = []
        for pu, pv in ((su, sv), (sv, su)):
            nc, nr = max(1, round(b["w"] / pu)), max(1, round(b["h"] / pv))
            if nc * nr < 6 or abs(nc * pu - b["w"]) > .15 * b["w"] or abs(nr * pv - b["h"]) > .15 * b["h"]:
                continue
            cells = cells_of(b, nc, nr)
            ins = [i for i in normal if b["mask"][int(np.clip(Q[i].centroid.y, 0, gray.shape[0] - 1)), int(np.clip(Q[i].centroid.x, 0, gray.shape[1] - 1))]]
            fit = float(np.median([max(iou(Q[i], c) for c in cells) for i in ins])) if len(ins) >= 4 else None
            fits.append((fit if fit is not None else -1, nc, nr, cells, len(ins)))
        if fits:
            plans.append((b, max(fits, key=lambda f: f[0])))
    ok = [(b, f) for b, f in plans if f[0] >= .7]
    if not ok:
        return objs, cnt
    final = list(ok)
    for b, f in plans:                                 # 正常框太少的區塊：向同圖吻合區塊借用格子數
        if f[0] >= .7 or f[4] >= 4:
            continue
        for b2, f2 in ok:
            if abs(b["w"] - b2["w"]) < .1 * b2["w"] and abs(b["h"] - b2["h"]) < .1 * b2["h"]:
                final.append((b, (f[0], f2[1], f2[2], cells_of(b, f2[1], f2[2]), f[4]))); cnt["borrowed"] += 1
                break
    remove, add = set(), []
    for b, (fit, nc, nr, cells, _) in final:
        cnt["blocks"] += 1
        ca = np.array([c.area for c in cells])
        ins = [i for i, q in enumerate(Q) if b["mask"][int(np.clip(q.representative_point().y, 0, gray.shape[0] - 1)), int(np.clip(q.representative_point().x, 0, gray.shape[1] - 1))]]
        kept = []
        for i in ins:
            ious = [iou(Q[i], c) for c in cells]; c = int(np.argmax(ious))
            # 真實預測驗證（11/5）：形狀正常、只是和等分格子對不齊的框其實是對的 → 一律保留；只拿掉形狀歪或大小離群的 solar_panel
            normal_shape = rectness(Q[i]) >= .85 and .6 * ca[c] <= A[i] <= 1.5 * ca[c]
            if normal_shape or objs[i]["label"] != "solar_panel":
                kept.append(Q[i])
            else:
                remove.add(i)
        for cell in cells:
            if sum(cell.intersection(k).area for k in kept) >= .3 * cell.area:
                continue
            m = np.zeros(gray.shape, np.uint8); cv2.fillPoly(m, [np.array(cell.exterior.coords, np.int32)], 1)
            if (b["mask"] & (m > 0)).sum() >= .8 * max(m.sum(), 1):
                add.append(np.array(cell.exterior.coords[:-1], np.float64))
    if not remove and not add:
        return objs, cnt
    if add and refine_fn is not None:
        # 低對比處修正模型可能把框拉歪（test_590 右上）：修正後和格子 IoU < 0.7 就用格子本身
        ref = refine_fn(add)
        add = [r if iou(P(r), P(a)) >= .7 else a for r, a in zip(ref, add)]
    out = [o for i, o in enumerate(objs) if i not in remove]
    out += [{"label": "solar_panel", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in a]} for a in add]
    cnt["removed"], cnt["added"] = len(remove), len(add)
    return out, cnt


def f1_of(pred, gt):
    import official_metric as M
    r, s = M.tiou_image([M.to_poly(o["points"]) for o in pred], [M.to_poly(o["points"]) for o in gt])
    R, Pp = r / max(len(gt), 1), s / max(len(pred), 1)
    return 2 * R * Pp / (R + Pp) if R + Pp else 0.0


def corrupt(gt, gray, rng):
    """模擬測試圖看到的錯誤：下半段黏連 / 亂切、隨機刪除；約 1/3 的圖刪掉一整個區塊的大部分外框。"""
    polys = [P(s["points"]) for s in gt]
    ys = np.array([q.centroid.y for q in polys]); cut = np.percentile(ys, 55)
    used, out = set(), []
    idx = list(range(len(gt))); rng.shuffle(idx)
    for i in idx:
        if i in used:
            continue
        low = ys[i] >= cut
        u = rng.random()
        if low and u < .18:                          # 黏連 2～3 片
            nb = [j for j in range(len(gt)) if j not in used and j != i and polys[i].distance(polys[j]) < 3]
            if nb:
                g = [i] + rng.sample(nb, min(len(nb), rng.choice([1, 2])))
                m = polys[g[0]]
                for j in g[1:]:
                    m = m.union(polys[j])
                used.update(g)
                out.append({"label": "solar_panel", "points": [list(map(float, p)) for p in list(m.minimum_rotated_rectangle.exterior.coords)[:-1]]})
                continue
        used.add(i)
        if low and u < .28:                          # 切成楔形碎片
            xy = np.asarray(gt[i]["points"], float)
            if len(xy) == 4:
                out.append({"label": "solar_panel", "points": [xy[0].tolist(), xy[1].tolist(), ((xy[1] + xy[2]) / 2).tolist(), ((xy[0] + xy[3]) / 2).tolist()]})
                continue
        if low and u < .34:
            continue                                 # 漏抓
        out.append({"label": "solar_panel", "points": gt[i]["points"]})
    if rng.random() < .35:                           # 整個區塊大部分刪除（test_590 型）
        bs = blocks(gray)
        if bs:
            b = rng.choice(bs)
            keep = []
            for o in out:
                c = P(o["points"]).representative_point()
                inside = b["mask"][int(np.clip(c.y, 0, gray.shape[0] - 1)), int(np.clip(c.x, 0, gray.shape[1] - 1))]
                if not (inside and rng.random() < .85):
                    keep.append(o)
            out = keep
    return out


def run_val(seed=0):
    import quad_refine as Q
    rng = random.Random(seed)
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    g2 = Q.load_groups("IR", "_xG02")                 # 沒看過 G02 的修正模型（模擬測試的新場址）
    rows = []
    fs = [f for f in sorted(glob.glob(os.path.join(ROOT, "9_16_train_set", "train", "IR", "label", "*.json"))) if grp.get(os.path.basename(f)[:-5]) == "G02"]
    for f in fs[::2]:
        i = os.path.basename(f)[:-5]
        gt = [{"label": "solar_panel", "points": s["points"]} for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        if len(gt) < 40:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg"))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ref = lambda polys: Q.refine_groups(g2, img, polys)
        clean, c0 = repair(gt, gray, ref)
        bad = corrupt(gt, gray, rng)
        fix0, c1 = repair(bad, gray, None)
        fix1, _ = repair(bad, gray, ref)
        rows.append((f1_of(clean, gt), f1_of(bad, gt), f1_of(fix0, gt), f1_of(fix1, gt), c0["removed"] + c0["added"], c1["removed"], c1["added"], c1["blocks"]))
    a = np.array(rows)
    print("G02 %d 張：乾淨標註→修補 %.4f（平均改動 %.2f 片）| 損壞 %.4f → 修補（未修正格子）%.4f → 修補 + 四角點 %.4f | 平均拿掉 %.1f、補 %.1f、吻合區塊 %.1f" % (
        len(a), a[:, 0].mean(), a[:, 4].mean(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean(), a[:, 5].mean(), a[:, 6].mean(), a[:, 7].mean()))


def run_real(mod, spec):
    """真實預測：留出圖正式流程輸出 + 四角點修正 → 修補前後 F1（依影像類型）。"""
    import pickle
    import quad_refine as Q
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from build_fg_refined_submission import short_side
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    from ovfix_val import fg
    import official_metric as M
    W, H = (1920, 1080) if mod == "EO" else (640, 512)
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.load_groups(mod, spec)
    acc = collections.defaultdict(lambda: np.zeros(4)); ch = collections.Counter()
    for (m, i), objs in sorted(raw.items()):
        if m != mod:
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        img = Q.imread(os.path.join(Q.TRAIN, mod, "image", i + ".jpg")); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        f = fg(img, o0, mod); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, W, H); f, _ = fix_image(f)
        ref = Q.refine_groups(grp, img, [np.asarray(o["points"], float) for o in f])
        cur = [dict(o, points=[[float(x), float(y)] for x, y in r]) for o, r in zip(f, ref)]
        new, c = repair(cur, gray, lambda p: Q.refine_groups(grp, img, p))
        kind = "EO" if mod == "EO" else ("dense" if short_side(o0) < 40 else "close")
        G = [M.to_poly(x) for x in load_gt(mod, i)]
        for nm, pl in (("before", cur), ("after", new)):
            r, s = M.tiou_image([M.to_poly(o["points"]) for o in pl], G); acc[(kind, nm)] += [r, s, len(G), len(pl)]
        ch[kind] += c["removed"] + c["added"]
    f1 = lambda a: 2 * (a[0] / a[2]) * (a[1] / a[3]) / (a[0] / a[2] + a[1] / a[3])
    for kind in sorted({k for k, _ in acc}):
        print("真實預測 %-6s 修正模型 %-14s：修補前 %.4f → 修補後 %.4f（改動 %d 片）" % (kind, spec, f1(acc[(kind, "before")]), f1(acc[(kind, "after")]), ch[kind]))


def run_test(base, out, spec_ir, spec_eo, kinds):
    import quad_refine as Q
    from build_fg_refined_submission import is_color, short_side
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    grp = {"IR": Q.load_groups("IR", spec_ir)} if {"dense", "close"} & set(kinds) else {}
    if "EO" in kinds:
        grp["EO"] = Q.load_groups("EO", spec_eo)
    tot = collections.defaultdict(collections.Counter); changed = []
    for k in sorted(S):
        if not S[k]:
            continue
        mod = "EO" if "/EO/" in k else "IR"
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        if mod == "EO":
            kind = "EO"
        elif is_color(img):
            continue
        else:
            kind = "dense" if short_side(S[k]) < 40 else "close"
        if kind not in kinds:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        new, c = repair(S[k], gray, lambda polys: Q.refine_groups(grp[mod], img, polys))
        tot[kind].update(c)
        if c["removed"] or c["added"]:
            changed.append((kind, k[-12:-4], c["removed"], c["added"], c["borrowed"])); S[k] = new
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s；有改動 %d 張 → %s（SHA-256 %s）" % ({a: dict(b) for a, b in tot.items()}, len(changed), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))
    for c in sorted(changed, key=lambda c: -(c[2] + c[3]))[:30]:
        print("   %s %s 拿掉 %d、補 %d、借用 %d" % c)
    json.dump(changed, open(os.path.join(HERE, "regrid_changes_%s.json" % "_".join(kinds)), "w"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        run_val(int(o.get("seed", 0)))
    elif sys.argv[1] == "real":
        run_real(o.get("mod", "IR"), o.get("refine", ",_s192"))
    else:
        run_test(o.get("base", "FINAL_submission_quadENS3.json"), o.get("out", "submission_TC_regrid.json"), o.get("refine", ",_s192"),
                 o.get("refine_eo", ",_s192,_s256"), o.get("kinds", "dense").split(","))
