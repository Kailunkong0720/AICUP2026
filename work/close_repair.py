# -*- coding: utf-8 -*-
"""灰階近拍外框修補（11/5）。近拍陣列常被影像邊緣切掉，dense_regrid 的區塊格子用不上；錯誤型態：
和正常框重疊的月牙 / D 形 / 細條碎片、一框跨兩片、面板沒框。
規則（只動 solar_panel；hotspot / crack 一律保留）：
  1. 壞框 = 形狀歪（矩形度 < 0.85）；或和別的框重疊 > 自身 10%，且不是「明顯好框」（矩形度 ≥ 0.95、面積 0.8～1.25 倍局部面板）。
     只因大小離群不算壞框（有些圖的列本來就不一樣大）。沒有壞框的圖完全不動。
  2. 暫時拿掉壞框，前景（亮度 > 10）扣掉保留框（外擴 1 px）→ 連通區塊；面積 < 0.35 片面板的忽略。
  3. 區塊估片數 n = round(面積 / 局部面板面積)；用它的最小外接矩形切成 nu × nv 格，要求格子邊長和局部面板邊長差 < 25%、區塊矩形度 ≥ 0.75。
  4. 區塊可解釋 → 落在其中的壞框拿掉、補上格子並過四角點模型（修完和格子 IoU < 0.7 就用格子）；不可解釋 → 該區塊的壞框原樣保留。
  5. 留下的壞框請四角點模型修兩次當提案：提案和好框重複、壞框形狀不規則（矩形度 < 0.9）且本身 ≥ 60% 被好框蓋住 → 刪除；提案落在沒框處（重疊 < 25%）、
     矩形度 ≥ 0.9、面積 0.6～1.5 倍局部面板 → 換成提案；其他不動。
用法：
  python close_repair.py val     灰階非密集場景：乾淨標註、人工損壞（碎片 / 跨片 / 漏框）
  python close_repair.py real    留出圖真實預測
  python close_repair.py test [base=FINAL_submission_regrid_all.json] [out=submission_TC_closefix.json] [refine=,_s192]
"""
import json, os, sys, glob, csv, random, pickle, hashlib, collections
import numpy as np
import cv2
from shapely.geometry import Polygon, box as sbox
from shapely import affinity

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def rectness(q):
    return q.area / max(q.minimum_rotated_rectangle.area, 1e-6)


def iou(a, b):
    if not a.intersects(b):
        return 0.0
    i = a.intersection(b).area
    return i / (a.area + b.area - i + 1e-9)


def sides(pts):
    (_, _), (w, h), _ = cv2.minAreaRect(np.asarray(pts, np.float32))
    return sorted((w, h))


def repair(objs, gray, refine_fn=None, fill_holes=False):
    """fill_holes：沒有壞框的前景區塊（≥ 0.5 片面板、大小合格子）也補框 = 漏抓的面板。"""
    Q = [P(o["points"]) for o in objs]
    cnt = collections.Counter()
    n = len(Q)
    if n < 4:
        return objs, cnt
    A = np.array([q.area for q in Q]); C = np.array([[q.centroid.x, q.centroid.y] for q in Q])
    R = np.array([rectness(q) for q in Q])
    shape_ok = R >= .9
    if shape_ok.sum() < 3:
        return objs, cnt
    idx_ok = np.where(shape_ok)[0]

    def local(i):
        o = idx_ok[idx_ok != i]
        nn = o[np.argsort(np.linalg.norm(C[o] - C[i], axis=1))[:6]]
        return float(np.median(A[nn])), np.median([sides(objs[j]["points"]) for j in nn], 0)
    loc = [local(i) for i in range(n)]
    clear_good = [R[i] >= .95 and .8 * loc[i][0] <= A[i] <= 1.25 * loc[i][0] for i in range(n)]
    bad = set()
    for i in range(n):
        if objs[i]["label"] != "solar_panel":
            continue
        if R[i] < .85:
            bad.add(i); continue
        for j in range(n):
            if j != i and Q[i].intersects(Q[j]) and Q[i].intersection(Q[j]).area > .1 * A[i] and not clear_good[i]:
                bad.add(i); break
    if not bad and not fill_holes:
        return objs, cnt
    cnt["bad"] = len(bad)
    H, W = gray.shape
    fg = (gray > 10).astype(np.uint8)
    cov = np.zeros((H, W), np.uint8)
    for i in range(n):
        if i not in bad:
            cv2.fillPoly(cov, [np.asarray(objs[i]["points"], np.int32)], 1)
    cov = cv2.dilate(cov, np.ones((3, 3), np.uint8))
    free = cv2.morphologyEx(fg & (1 - cov), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m, lab, st, _ = cv2.connectedComponentsWithStats(free, 4)
    remove, add = set(), []
    for c in range(1, m):
        members = [i for i in bad if lab[int(np.clip(Q[i].representative_point().y, 0, H - 1)), int(np.clip(Q[i].representative_point().x, 0, W - 1))] == c]
        ci = st[c][:2] + st[c][2:4] / 2
        ref = int(np.argmin(np.linalg.norm(C - ci, axis=1)))
        la, (sa, sb) = loc[ref]
        if st[c, cv2.CC_STAT_AREA] < .35 * la or (not members and (not fill_holes or st[c, cv2.CC_STAT_AREA] < .5 * la)):
            continue
        cont = max(cv2.findContours((lab == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        rect = cv2.minAreaRect(cont)
        (cx, cy), (rw, rh), ang = rect
        if st[c, cv2.CC_STAT_AREA] < .75 * rw * rh:
            cnt["unexplained"] += 1; continue
        k = max(1, int(round(st[c, cv2.CC_STAT_AREA] / la)))
        best = None
        for nu in range(1, k + 1):
            if k % nu:
                continue
            nv = k // nu
            for a, b in ((sa, sb), (sb, sa)):
                err = max(abs(rw / nu - a) / a, abs(rh / nv - b) / b)
                # 貼影像邊緣的截斷面板可以小於局部面板（單片時放寬）
                edge = st[c, 0] <= 2 or st[c, 1] <= 2 or st[c, 0] + st[c, 2] >= W - 2 or st[c, 1] + st[c, 3] >= H - 2
                if k == 1 and edge:
                    err = max(rw / nu / a - 1, rh / nv / b - 1, 0)
                if best is None or err < best[0]:
                    best = (err, nu, nv)
        if best is None or best[0] > .25:
            cnt["unexplained"] += 1; continue
        _, nu, nv = best
        box = cv2.boxPoints(rect).astype(np.float64)
        ctr = box.mean(0); box = box[np.argsort(np.arctan2(box[:, 1] - ctr[1], box[:, 0] - ctr[0]))]
        TL, TR, BR, BL = np.roll(box, -int(np.argmin(box.sum(1))), 0)
        # 切分方向要和 rw / rh 對應：TL→TR 的長度是 rw 還是 rh
        if abs(np.linalg.norm(TR - TL) - rw) > abs(np.linalg.norm(TR - TL) - rh):
            nu, nv = nv, nu

        def pt(s, t):
            return (1 - t) * ((1 - s) * TL + s * TR) + t * ((1 - s) * BL + s * BR)
        cells = [np.array([pt(i / nu, j / nv), pt((i + 1) / nu, j / nv), pt((i + 1) / nu, (j + 1) / nv), pt(i / nu, (j + 1) / nv)]) for i in range(nu) for j in range(nv)]
        remove.update(members); add += cells
        cnt["holes"] += 0 if members else len(cells)
    if add and refine_fn is not None:
        ref = refine_fn(add)
        add = [r if iou(P(r), P(a)) >= .7 else a for r, a in zip(ref, add)]
    # 5. 留下的壞框（區塊無法解釋）：請四角點模型修兩次當提案。
    #    提案和好框重複 → 多餘碎片，刪掉；落在沒框處且大小合理 → 換成提案；其他不動。
    rest = sorted([i for i in bad if i not in remove], key=lambda i: -A[i])
    if rest and refine_fn is not None:
        cand = refine_fn(refine_fn([np.asarray(objs[i]["points"], np.float64) for i in rest]))
        kept = [Q[i] for i in range(n) if i not in bad] + [P(a) for a in add]
        for i, c in zip(rest, cand):
            q = P(c)
            if not q.is_valid or q.area <= 0:
                continue
            la = loc[i][0]
            over = sum(q.intersection(k).area for k in kept) / q.area
            if max([iou(q, k) for k in kept] + [0]) >= .5 or over >= .7:
                # 真的多餘碎片本身要大多被好框蓋住；否則是被切掉的窄面板（test_034 底排），提案跑到鄰片也不能刪
                # 另外要形狀不規則：方正的窄框可能是真面板，只是上一排的框太長蓋住它
                if R[i] < .9 and sum(Q[i].intersection(k).area for k in kept) >= .6 * A[i]:
                    remove.add(i); cnt["dup_deleted"] += 1
            elif rectness(q) >= .9 and .6 * la <= q.area <= 1.5 * la and over < .25:
                remove.add(i); add.append(np.asarray(c, np.float64)); kept.append(q); cnt["replaced"] += 1
    # 6. 差不多的替換（新舊 IoU ≥ 0.85，多半是貼邊框）沒修到錯誤、又驗證不到（這些圖都在 Private）→ 還原
    for i in sorted(remove):
        match = [t for t, a in enumerate(add) if iou(Q[i], P(a)) >= .85]
        if match:
            remove.discard(i); add.pop(match[0]); cnt["reverted"] += 1
    if not remove and not add:
        return objs, cnt
    out = [o for i, o in enumerate(objs) if i not in remove]
    out += [{"label": "solar_panel", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in a]} for a in add]
    cnt["removed"], cnt["added"] = len(remove), len(add)
    return out, cnt


def f1_of(pred, gt):
    import official_metric as M
    r, s = M.tiou_image([M.to_poly(o["points"]) for o in pred], [M.to_poly(o["points"]) for o in gt])
    R, Pp = r / max(len(gt), 1), s / max(len(pred), 1)
    return 2 * R * Pp / (R + Pp) if R + Pp else 0.0


def corrupt(gt, rng):
    """模擬近拍錯誤：面板上疊月牙 / 細條碎片（重複框）、一框跨兩片、切掉一半並伸進鄰片、漏框。"""
    polys = [P(s["points"]) for s in gt]
    out, used = [], set()
    idx = list(range(len(gt))); rng.shuffle(idx)
    for i in idx:
        if i in used:
            continue
        u = rng.random(); xy = np.asarray(gt[i]["points"], float)
        if u < .06 and len(xy) == 4:                          # 正常框 + 疊一個細條 / 半塊碎片
            out.append({"label": "solar_panel", "points": gt[i]["points"]}); used.add(i)
            t = rng.uniform(.25, .55)
            out.append({"label": "solar_panel", "points": [xy[0].tolist(), (xy[0] + t * (xy[1] - xy[0])).tolist(), (xy[3] + t * (xy[2] - xy[3])).tolist(), xy[3].tolist()]})
        elif u < .10:                                         # 一框跨兩片
            nb = [j for j in range(len(gt)) if j not in used and j != i and polys[i].distance(polys[j]) < 4]
            if nb:
                j = rng.choice(nb); used.update((i, j))
                out.append({"label": "solar_panel", "points": [list(map(float, p)) for p in list(polys[i].union(polys[j]).minimum_rotated_rectangle.exterior.coords)[:-1]]})
            else:
                used.add(i); out.append({"label": "solar_panel", "points": gt[i]["points"]})
        elif u < .14 and len(xy) == 4:                        # 歪框（五邊形缺角）
            used.add(i); out.append({"label": "solar_panel", "points": [xy[0].tolist(), ((xy[0] + xy[1]) / 2).tolist(), ((xy[1] + xy[2]) / 2).tolist(), xy[2].tolist(), xy[3].tolist()]})
        elif u < .17:                                         # 漏框
            used.add(i)
        else:
            used.add(i); out.append({"label": "solar_panel", "points": gt[i]["points"]})
    return out


def run_val(seed=0, mod="IR", holes=False):
    import quad_refine as Q
    rng = random.Random(seed)
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    g4 = Q.load_groups(mod, "_xG04")                  # 只評 G04：補框用沒看過 G04 的修正模型（模擬測試的新場址）
    rows = []
    fs = [f for f in sorted(glob.glob(os.path.join(ROOT, "9_16_train_set", "train", mod, "label", "*.json"))) if grp.get(os.path.basename(f)[:-5]) == "G04"]
    for f in fs[::2]:
        i = os.path.basename(f)[:-5]
        gt = [{"label": "solar_panel", "points": s["points"]} for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        if len(gt) < 4:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, mod, "image", i + ".jpg")); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ref = lambda polys: Q.refine_groups(g4, img, polys)
        clean, c0 = repair(gt, gray, ref, holes)
        bad = corrupt(gt, rng)
        fix0, c1 = repair(bad, gray, None, holes); fix1, _ = repair(bad, gray, ref, holes)
        rows.append((f1_of(clean, gt), f1_of(bad, gt), f1_of(fix0, gt), f1_of(fix1, gt), c0["removed"] + c0["added"], c1["removed"], c1["added"], c1["unexplained"]))
    a = np.array(rows)
    print("%s G04 %d 張（補洞 %s）：乾淨標註→修補 %.4f（平均改動 %.2f 片）| 損壞 %.4f → 修補 %.4f → 修補 + 四角點 %.4f | 平均拿掉 %.2f、補 %.2f、無法解釋 %.2f" % (
        mod, len(a), holes, a[:, 0].mean(), a[:, 4].mean(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean(), a[:, 5].mean(), a[:, 6].mean(), a[:, 7].mean()))


def run_real_eo(spec, holes):
    """EO 留出圖真實預測：正式流程 + 四角點 → 修補前後。"""
    import quad_refine as Q
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    from ovfix_val import fg as fgfn
    import official_metric as M
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.load_groups("EO", spec)
    acc = {"before": np.zeros(4), "after": np.zeros(4)}; ch = 0; n = 0; nimg = 0; tot = collections.Counter()
    for (m, i), objs in sorted(raw.items()):
        if m != "EO":
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "EO")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        img = Q.imread(os.path.join(Q.TRAIN, "EO", "image", i + ".jpg")); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        f = fgfn(img, o0, "EO"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, 1920, 1080); f, _ = fix_image(f)
        ref = Q.refine_groups(grp, img, [np.asarray(o["points"], float) for o in f])
        cur = [dict(o, points=[[float(x), float(y)] for x, y in r]) for o, r in zip(f, ref)]
        new, c = repair(cur, gray, lambda p: Q.refine_groups(grp, img, p), holes)
        tot.update(c)
        G = [M.to_poly(x) for x in load_gt("EO", i)]
        for nm, pl in (("before", cur), ("after", new)):
            r, s = M.tiou_image([M.to_poly(o["points"]) for o in pl], G); acc[nm] += [r, s, len(G), len(pl)]
        ch += c["removed"] + c["added"]; nimg += bool(c["removed"] or c["added"]); n += 1
    f1 = lambda a: 2 * (a[0] / a[2]) * (a[1] / a[3]) / (a[0] / a[2] + a[1] / a[3])
    print("真實預測 EO %d 張（補洞 %s）：修補前 %.4f → 修補後 %.4f（改動 %d 片、%d 張）%s" % (n, holes, f1(acc["before"]), f1(acc["after"]), ch, nimg, dict(tot)))


def run_test_eo(base, out, spec, holes):
    import quad_refine as Q
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    grp = Q.load_groups("EO", spec)
    tot = collections.Counter(); changed = []
    for k in sorted(S):
        if "/EO/" not in k or not S[k]:
            continue
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        new, c = repair(S[k], gray, lambda polys: Q.refine_groups(grp, img, polys), holes)
        tot.update(c)
        if c["removed"] or c["added"]:
            changed.append((k[-12:-4], c["removed"], c["added"], c["holes"])); S[k] = new
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s；有改動 %d 張 → %s（SHA-256 %s）" % (dict(tot), len(changed), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))
    print(sorted(changed, key=lambda c: -(c[1] + c[2]))[:40])
    json.dump(changed, open(os.path.join(HERE, "eo_close_changes.json"), "w"))


def run_test_color(base, out, holes):
    """彩色 IR：只修明顯壞掉的框（碎片、漏框），補的框直接用前景格子；四角點模型沒有彩色 GT（排行榜驗證過不能用），不呼叫。"""
    from build_fg_refined_submission import is_color
    from ir_color import normalize_ir
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    tot = collections.Counter(); changed = []
    for k in sorted(S):
        if "/IR/" not in k or not S[k]:
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        if not is_color(img):
            continue
        gray = cv2.cvtColor(normalize_ir(img), cv2.COLOR_BGR2GRAY)
        new, c = repair(S[k], gray, None, holes)
        tot.update(c)
        if c["removed"] or c["added"]:
            changed.append((k[-12:-4], c["removed"], c["added"], c["holes"])); S[k] = new
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s；有改動 %d 張 → %s（SHA-256 %s）" % (dict(tot), len(changed), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))
    print(sorted(changed, key=lambda c: -(c[1] + c[2]))[:40])
    json.dump(changed, open(os.path.join(HERE, "color_close_changes.json"), "w"))


def run_real(spec):
    import quad_refine as Q
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from build_fg_refined_submission import short_side
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    from ovfix_val import fg as fgfn
    import official_metric as M
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.load_groups("IR", spec)
    acc = {"before": np.zeros(4), "after": np.zeros(4)}; ch = 0; n = 0; nimg = 0
    for (m, i), objs in sorted(raw.items()):
        if m != "IR":
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "IR")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        if short_side(o0) < 40:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg")); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        f = fgfn(img, o0, "IR"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, 640, 512); f, _ = fix_image(f)
        ref = Q.refine_groups(grp, img, [np.asarray(o["points"], float) for o in f])
        cur = [dict(o, points=[[float(x), float(y)] for x, y in r]) for o, r in zip(f, ref)]
        new, c = repair(cur, gray, lambda p: Q.refine_groups(grp, img, p))
        G = [M.to_poly(x) for x in load_gt("IR", i)]
        for nm, pl in (("before", cur), ("after", new)):
            r, s = M.tiou_image([M.to_poly(o["points"]) for o in pl], G); acc[nm] += [r, s, len(G), len(pl)]
        ch += c["removed"] + c["added"]; nimg += bool(c["removed"] or c["added"]); n += 1
    f1 = lambda a: 2 * (a[0] / a[2]) * (a[1] / a[3]) / (a[0] / a[2] + a[1] / a[3])
    print("真實預測 近拍 %d 張（修正模型 %s）：修補前 %.4f → 修補後 %.4f（改動 %d 片、%d 張）" % (n, spec, f1(acc["before"]), f1(acc["after"]), ch, nimg))


def run_test(base, out, spec):
    import quad_refine as Q
    from build_fg_refined_submission import is_color, short_side
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    grp = Q.load_groups("IR", spec)
    tot = collections.Counter(); changed = []
    for k in sorted(S):
        if "/IR/" not in k or not S[k]:
            continue
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        if is_color(img) or short_side(S[k]) < 40:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        new, c = repair(S[k], gray, lambda polys: Q.refine_groups(grp, img, polys))
        tot.update(c)
        if c["removed"] or c["added"]:
            changed.append((k[-12:-4], c["removed"], c["added"])); S[k] = new
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s；有改動 %d 張 → %s（SHA-256 %s）" % (dict(tot), len(changed), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))
    print(sorted(changed, key=lambda c: -(c[1] + c[2]))[:40])
    json.dump(changed, open(os.path.join(HERE, "close_changes.json"), "w"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    holes = o.get("holes", "0") == "1"
    if sys.argv[1] == "val":
        run_val(int(o.get("seed", 0)), o.get("mod", "IR"), holes)
    elif sys.argv[1] == "real":
        run_real(o.get("refine", ",_s192"))
    elif sys.argv[1] == "real_eo":
        run_real_eo(o.get("refine", ",_s192,_s256"), holes)
    elif sys.argv[1] == "test_color":
        run_test_color(o.get("base", "FINAL_submission_regrid_all.json"), o.get("out", "submission_TC_colorrepair.json"), holes)
    elif sys.argv[1] == "test_eo":
        run_test_eo(o.get("base", "submission_TC_closefix2.json"), o.get("out", "submission_TC_eorepair.json"), o.get("refine", ",_s192,_s256"), holes)
    else:
        run_test(o.get("base", "FINAL_submission_regrid_all.json"), o.get("out", "submission_TC_closefix.json"), o.get("refine", ",_s192"))
