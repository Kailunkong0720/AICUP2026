# -*- coding: utf-8 -*-
"""EO 面板碎片合併（11/7）。EO 修補讓 solar +0.00069，但還有面板被切成上下兩片、中間帶狀重疊：重疊不到 10%，close_repair 不算壞框；
merge_fix 則在四角點修正之前跑，要求矩形度 < 0.85，碎片修正後變成漂亮的四邊形就抓不到。
規則（只動 solar_panel）：
  局部面板 = 最近 8 個明顯好框（矩形度 ≥ 0.93，排除正在檢查的片）的面積與邊長中位數。
  A. 合併：相鄰（距離 < 3 px）、面積都 < 0.82 片的 2～3 塊，最小外接矩形 R 要符合：
     邊長和局部面板差 < 12%、面積 0.85～1.18 片、聯集 / R ≥ 0.88、和其他框重疊 < 10%、前景佔 R ≥ 85% → 換成 R，過四角點模型（修完 IoU < 0.7 就用 R）。
  B. 刪除：面積 < 0.45 片、≥ 50% 被其他單一框蓋住、不貼影像邊緣 → 帶狀殘骸，刪除。
貼影像邊緣的片（截斷面板）不當碎片處理。
用法：
  python eo_frag.py val                     留出圖真實預測前後比較
  python eo_frag.py test base=a.json out=b.json [spec=,_s192,_s256] [sheet=資料夾]
"""
import collections, hashlib, itertools, json, os, pickle, sys
import numpy as np
import cv2
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from close_repair import P, rectness, iou


SMALL = float(os.environ.get("EF_SMALL", .82))   # 碎片面積上限（片）
EDGE = os.environ.get("EF_EDGE") == "1"           # 第二輪：貼影像邊緣的片也當候選


def rect_pts(geom_pts):
    return cv2.boxPoints(cv2.minAreaRect(np.asarray(geom_pts, np.float32))).astype(np.float64)


def split_is_real(ids, C, Q, n, tol=8.0, reach=60.0):
    """第二輪保護：碎片之間的分割線，如果和旁邊其他框的邊對齊，就是真正的列 / 行界線，不是把一片切開。
    做法：沿碎片中心連線方向投影，看鄰框（沿分割線方向 reach 以內）有沒有邊落在分割位置 ± tol。"""
    for a, b in zip(ids, ids[1:]):
        d = C[b] - C[a]; L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        d = d / L; t = np.array([-d[1], d[0]])
        s = float((C[a] + C[b]) @ d / 2); ca = float(C[a] @ t)
        half = max(abs((np.asarray(Q[x].exterior.coords) @ t) - ca).max() for x in (a, b))
        for k in range(n):
            if k in ids:
                continue
            xy = np.asarray(Q[k].exterior.coords)
            pt = xy @ t
            if pt.max() < ca - half - reach or pt.min() > ca + half + reach:
                continue
            if min(abs(pt.max() - ca), abs(pt.min() - ca)) < .5 * half:
                continue          # 和碎片同一條線上（上下方的框），不算旁邊
            pd = xy @ d
            if abs(pd.min() - s) < tol or abs(pd.max() - s) < tol:
                return True
    return False


def order4(b):
    c = b.mean(0); b = b[np.argsort(np.arctan2(b[:, 1] - c[1], b[:, 0] - c[0]))]
    return np.roll(b, -int(np.argmin(b.sum(1))), 0)


def fix(objs, gray, refine_fn=None):
    n = len(objs); cnt = collections.Counter()
    if n < 6:
        return objs, cnt, []
    H, W = gray.shape; fg = gray > 10
    Q = [P(o["points"]) for o in objs]; A = np.array([q.area for q in Q]); C = np.array([[q.centroid.x, q.centroid.y] for q in Q])
    R = np.array([rectness(q) for q in Q]); B = [q.bounds for q in Q]
    solar = [o["label"] == "solar_panel" for o in objs]
    edge = [b[0] <= 3 or b[1] <= 3 or b[2] >= W - 4 or b[3] >= H - 4 for b in B]
    # 好框要排除碎片本身：碎片修正後常常是漂亮的四邊形，只看矩形度會把壞區的局部尺寸帶偏
    med = float(np.median(A))
    good = np.where((R >= .93) & (A >= .75 * med) & (A <= 1.3 * med))[0]
    if len(good) < 6:
        return objs, cnt, []
    S = [sorted(cv2.minAreaRect(np.asarray(o["points"], np.float32))[1]) for o in objs]

    def local(i, excl=()):
        g = np.array([x for x in good if x != i and x not in excl])
        nn = g[np.argsort(np.linalg.norm(C[g] - C[i], axis=1))[:8]]
        return float(np.median(A[nn])), np.median(np.array([S[j] for j in nn]), 0)
    # EDGE=1：貼影像邊緣的片也當候選（第二輪）。截斷面板只會短一個方向，所以長邊不能超過局部面板，短邊可以較短
    small = [i for i in range(n) if solar[i] and (EDGE or not edge[i]) and A[i] < SMALL * local(i)[0]]
    used, add, log = set(), [], []
    near = {i: [j for j in small if j != i and Q[i].distance(Q[j]) < 3] for i in small}
    # 候選組合 = 鄰接圖上連通的 2～3 塊（上、中、下三塊時，上下不相鄰也算）
    combos = {2: [], 3: []}
    for i in small:
        for j in near[i]:
            if j > i:
                combos[2].append((i, j))
            for k in near[j]:
                if k != i:
                    t = tuple(sorted((i, j, k)))
                    if t not in combos[3]:
                        combos[3].append(t)
    for size in (2, 3):
        for ids in combos[size]:
            i = ids[0]
            for _ in (0,):
                if any(x in used for x in ids):
                    continue
                pts = np.vstack([np.asarray(objs[x]["points"], float) for x in ids])
                r = rect_pts(pts); RP = P(r)
                la, (sa, sb) = local(i, ids)
                rs = sorted(cv2.minAreaRect(pts.astype(np.float32))[1])
                if any(edge[x] for x in ids):
                    # 截斷只會短長邊：短邊要和面板相符，長邊不能超過面板。並排的兩片截斷面板短邊不符，不會通過
                    if abs(rs[0] - sa) / sa > .12 or rs[1] > 1.12 * sb or RP.area > 1.18 * la or RP.area < .3 * la:
                        continue
                elif max(abs(rs[0] - sa) / sa, abs(rs[1] - sb) / sb) > .12 or not .85 * la <= RP.area <= 1.18 * la:
                    continue
                if EDGE and split_is_real(ids, C, Q, n):
                    continue
                U = unary_union([Q[x] for x in ids])
                if U.area / max(RP.area, 1e-6) < .88:
                    continue
                # 陣列裡本來就有半片大小的面板：附近一半以上的片和這些片一樣大，就不是碎片
                oth = np.array([x for x in range(n) if x not in ids])
                nn8 = oth[np.argsort(np.linalg.norm(C[oth] - C[i], axis=1))[:8]]
                if any((np.abs(A[nn8] / max(A[x], 1e-6) - 1) < .2).sum() >= 4 for x in ids):
                    continue
                # 其他框和 R 重疊：大半落在 R 內的小框是同一片的第三塊碎片，一起收掉；其他情況代表 R 跨到別片，放棄
                extra, blocked = [], False
                for k in range(n):
                    if k in ids or not Q[k].intersects(RP):
                        continue
                    x = Q[k].intersection(RP).area
                    if x <= .1 * min(A[k], RP.area):
                        continue
                    if solar[k] and k not in used and x >= .6 * A[k] and A[k] < .82 * la:
                        extra.append(k)
                    else:
                        blocked = True; break
                if blocked:
                    continue
                m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(r).astype(np.int32)], 1)
                if fg[m > 0].mean() < .85:
                    continue
                all_ids = tuple(ids) + tuple(extra)
                used.update(all_ids); add.append((order4(r), all_ids)); cnt["merged"] += 1; cnt["pieces"] += len(all_ids); log.append(("merge", [objs[x]["points"] for x in all_ids], r.tolist()))
    drop = set()
    for i in range(n):
        if i in used or not solar[i] or edge[i]:
            continue
        la, _ = local(i)
        if A[i] >= .45 * la:
            continue
        for k in range(n):
            if k != i and k not in drop and A[k] > A[i] and Q[k].intersects(Q[i]) and Q[k].intersection(Q[i]).area >= .5 * A[i]:
                drop.add(i); cnt["dropped"] += 1; log.append(("drop", [objs[i]["points"]], None)); break
    if not used and not drop:
        return objs, cnt, []
    new = [o for i, o in enumerate(objs) if i not in used and i not in drop]
    if add:
        rs = [a for a, _ in add]
        ref = refine_fn(rs) if refine_fn is not None else rs
        for r0, r1, (_, ids) in zip(rs, ref, add):
            use = r1 if iou(P(r1), P(r0)) >= .7 else r0
            new.append({"label": "solar_panel", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in use]})
    return new, cnt, log


def run_val(spec):
    import quad_refine as Q
    import official_metric as M
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    from ovfix_val import fg as fgfn
    from close_repair import repair
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.load_groups("EO", spec)
    acc = {"before": np.zeros(4), "after": np.zeros(4), "clean": np.zeros(4)}; tot = collections.Counter(); imgs = []; cg = collections.Counter()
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
        cur, _ = repair(cur, gray, lambda p: Q.refine_groups(grp, img, p), True)
        new, c, _ = fix(cur, gray, lambda p: Q.refine_groups(grp, img, p))
        tot.update(c)
        if c:
            imgs.append((i, dict(c)))
        Gxy = load_gt("EO", i); G = [M.to_poly(x) for x in Gxy]
        for nm, pl in (("before", cur), ("after", new)):
            r, s = M.tiou_image([M.to_poly(o["points"]) for o in pl], G); acc[nm] += [r, s, len(G), len(pl)]
        gt_objs = [{"label": "solar_panel", "points": [[float(a), float(b)] for a, b in g]} for g in Gxy if len(g) >= 3]
        clean, c2, _ = fix(gt_objs, gray, None); cg.update(c2)
    f1 = lambda a: 2 * (a[0] / a[2]) * (a[1] / a[3]) / (a[0] / a[2] + a[1] / a[3])
    print("EO 留出圖真實預測：修補前 %.5f → 修補後 %.5f；改動 %s；影像 %s；乾淨 GT 誤觸發 %s" % (f1(acc["before"]), f1(acc["after"]), dict(tot), imgs, dict(cg)), flush=True)


def run_test(base, out, spec, sheet):
    import quad_refine as Q
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8")); B = json.loads(json.dumps(S))
    grp = None; tot = collections.Counter(); changed = []
    for k in sorted(S):
        if "/EO/" not in k or not S[k]:
            continue
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        new0, c0, _ = fix(S[k], gray, None)
        if not c0:
            continue
        if grp is None:
            grp = Q.load_groups("EO", spec)
        new, c, log = fix(S[k], gray, lambda p: Q.refine_groups(grp, img, p))
        tot.update(c); S[k] = new; changed.append((k, dict(c), log))
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s；改動 %d 張 → %s（SHA-256 %s）" % (dict(tot), len(changed), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()), flush=True)
    print([(k[-12:-4], c) for k, c, _ in changed], flush=True)
    if sheet:
        tiles = []
        for k, c, log in changed:
            I = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            for kind, polys, r in log[:2]:
                A = np.vstack([np.asarray(x, float) for x in polys]); x0, y0 = np.maximum(A.min(0) - 70, 0).astype(int); x1, y1 = (A.max(0) + 70).astype(int)
                C = I[y0:y1, x0:x1]
                a = C.copy(); b = C.copy()
                for o in B[k]:
                    cv2.polylines(a, [np.round(np.asarray(o["points"]) - [x0, y0]).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
                for x in polys:
                    cv2.polylines(a, [np.round(np.asarray(x) - [x0, y0]).astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
                old = [json.dumps(o["points"]) for o in B[k]]
                for o in S[k]:
                    isnew = json.dumps(o["points"]) not in old
                    cv2.polylines(b, [np.round(np.asarray(o["points"]) - [x0, y0]).astype(np.int32)], True, (255, 0, 255) if isnew else (0, 255, 0), 2 if isnew else 1, cv2.LINE_AA)
                T = np.hstack([cv2.resize(a, (240, 240)), cv2.resize(b, (240, 240))])
                cv2.putText(T, "%s %s" % (k[-12:-4], kind), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2)
                tiles.append(T)
        for s in range(0, len(tiles), 16):
            t = tiles[s:s + 16]
            while len(t) < 16:
                t.append(np.zeros((240, 480, 3), np.uint8))
            cv2.imwrite(os.path.join(sheet, "eo_frag_%d.jpg" % (s // 16)), np.vstack([np.hstack(t[i:i + 4]) for i in range(0, 16, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        run_val(o.get("spec", ",_s192,_s256"))
    else:
        run_test(o["base"], o["out"], o.get("spec", ",_s192,_s256"), o.get("sheet"))
