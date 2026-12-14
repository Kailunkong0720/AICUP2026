# -*- coding: utf-8 -*-
"""[fork-3] 12/01：方框以外的「燒進畫面 / 熱點環」標記 —— 通用環形偵測（全自動規則，不指定影像）。
觀察（目視 test_069 等）：除了主線的小方框（sq_marker / sq_filter2），彩色面板上還有「亮心 + 暗環 + 外圍熱暈」的**圓形環**，
以及被面板邊緣截斷一半的環。這裡用同一套環形比對找這些（圓形、可截斷），並排除主線方框中心 6 px 內的。
做法（灰階 = cv2 BGR→GRAY 原圖亮度，同 sq_marker；前景 = 非黑像素 RGB 和 ≥ 30）：
  對半徑 r ∈ {3, …, 8}（暗環中心半徑）：內盤 d ≤ r − 1.5、暗環 r − 0.5 ≤ d ≤ r + 0.5、外環 r + 1.5 ≤ d ≤ r + 3.5，
  只用前景像素算平均（masked mean = conv(G·fg) / conv(fg)）。暗環切 8 個扇區：扇區有效 = 前景覆蓋 ≥ 50%；
  扇區暗 = 外環 − 扇區暗環 ≥ do 且 內盤 − 扇區暗環 ≥ di。
  條件：內盤覆蓋 ≥ 0.9（中心在面板內）、有效扇區 ≥ 4、暗扇區 ≥ max(4, 0.75 × 有效扇區)、內盤 ≥ 150（亮心）；
  分數 = min(內盤 − 暗環, 外環 − 暗環)（暗環只算有效扇區）。半徑間取最大、6 px 非極大值抑制；中心須在彩色面板多邊形內。
  「截斷環」= 有效扇區 < 8（被面板邊緣切掉）。
輸出：work/fork3_marker_hits.json（{影像: [[cx, cy, r, 分數, 暗扇區, 有效扇區], …]}）、work/fork3_marker_scores.json（{影像: {面板序號: 最大分數}}）
用法：python fork3_marker.py scan [di=12] [do=10]
      python fork3_marker.py sheet [n=48] [seed=0]     隨機抽樣拼圖（精度目視）
      python fork3_marker.py stats [base=submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45.json]
      python fork3_marker.py build k=<N> [min_score=…]  → <base>_MK<N>.json（只加，未選的有標記面板依分數）
"""
import collections, hashlib, json, os, random, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SCR = r"C:\Users\admin\AppData\Local\Temp\claude\88a38d2c849132b2\7ea15a75-ed38-446f-a3c0-79c6363d476b\scratchpad"
BASE = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45.json"


def kernels(r):
    R = r + 4; yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; d = np.hypot(yy, xx); ang = np.arctan2(yy, xx)
    inner = (d <= r - 1.5).astype(np.float32)
    ring = ((d >= r - 0.5) & (d <= r + 0.5)).astype(np.float32)
    outer = ((d >= r + 1.5) & (d <= r + 3.5)).astype(np.float32)
    sect = [(ring * (((ang + np.pi) // (np.pi / 4)) % 8 == s)).astype(np.float32) for s in range(8)]
    return inner, outer, sect


def mmean(G, fg, K):
    a = cv2.filter2D(G * fg, -1, K, borderType=cv2.BORDER_CONSTANT); b = cv2.filter2D(fg, -1, K, borderType=cv2.BORDER_CONSTANT)
    return a / np.maximum(b, 1e-6), b / K.sum()


def scan_image(img, di, do):
    G = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fg = (img.astype(np.int32).sum(2) >= 30).astype(np.float32)
    best = np.full(G.shape, -1e9, np.float32); info = {}
    for r in range(3, 9):
        inner_k, outer_k, sect = kernels(r)
        mi, ci = mmean(G, fg, inner_k); mo, co = mmean(G, fg, outer_k)
        S = [mmean(G, fg, k) for k in sect]
        valid = np.stack([c >= 0.5 for _, c in S]); ringv = np.stack([m for m, _ in S])
        dark = valid & (mo[None] - ringv >= do) & (mi[None] - ringv >= di)
        nv = valid.sum(0); nd = dark.sum(0)
        ringmean = np.where(valid, ringv, 0).sum(0) / np.maximum(nv, 1)
        sc = np.minimum(mi - ringmean, mo - ringmean)
        ok = (ci >= 0.9) & (nv >= 4) & (nd >= np.maximum(4, np.ceil(0.75 * nv))) & (mi >= 150)
        sc = np.where(ok, sc, -1e9)
        upd = sc > best
        best = np.where(upd, sc, best)
        for name, arr in (("r", np.full(G.shape, r)), ("nd", nd), ("nv", nv)):
            info[name] = np.where(upd, arr, info.get(name, np.zeros(G.shape)))
    # 6 px 非極大值抑制
    mx = cv2.dilate(best, np.ones((13, 13), np.uint8))
    ys, xs = np.where((best == mx) & (best > -1e8))
    return [(float(x), float(y), int(info["r"][y, x]), float(best[y, x]), int(info["nd"][y, x]), int(info["nv"][y, x])) for y, x in zip(ys, xs)]


def panels():
    import color_base
    d, keys, sel, by = color_base.load()
    return d, keys, sel, by


def scan(di, do):
    d, keys, sel, by = panels()
    sq = json.load(open(os.path.join(HERE, "sq_marker_hits_f2_t14.json")))
    hits, scores, n_ex = {}, {}, 0
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        polys = {j: np.array(sel[k][j]["points"], np.float32) for j in by[k]}
        out = []
        for cx, cy, r, s, nd, nv in scan_image(img, di, do):
            if any(np.hypot(cx - q[0], cy - q[1]) <= 6 for q in sq.get(k, [])):
                n_ex += 1; continue
            js = [j for j, P in polys.items() if cv2.pointPolygonTest(P, (cx, cy), False) >= 0]
            if not js:
                continue
            out.append([round(cx, 1), round(cy, 1), r, round(s, 2), nd, nv, js[0]])
            scores.setdefault(k, {})[str(js[0])] = max(scores.get(k, {}).get(str(js[0]), 0), round(s, 2))
        hits[k] = out
    json.dump(hits, open(os.path.join(HERE, "fork3_marker_hits.json"), "w"))
    full = {k: {str(j): scores.get(k, {}).get(str(j), 0.0) for j in by[k]} for k in by}
    json.dump(full, open(os.path.join(HERE, "fork3_marker_scores.json"), "w"))
    allh = [h for v in hits.values() for h in v]
    print("環形標記 %d 個（%d 張圖）；排除主線方框 6 px 內 %d 個；截斷環（有效扇區 < 8）%d；半徑分布 %s" % (
        len(allh), sum(1 for v in hits.values() if v), n_ex, sum(1 for h in allh if h[5] < 8), dict(collections.Counter(h[2] for h in allh))))
    print("分數分位 50/75/90：%s" % np.percentile([h[3] for h in allh], [50, 75, 90]).round(1) if allh else "")


def closed(h):
    """12/01 抽樣後加的規則：暗環要幾乎封閉 —— 面板暗縫交叉處通常只有 6/8 扇區暗。
    完整環（有效 8 扇區）至少 7 扇區暗（容許方框那種 C 形缺口）；被面板邊截斷（有效 6–7 扇區）則全部要暗。"""
    nd, nv = h[4], h[5]
    return (nv == 8 and nd >= 7) or (nv in (6, 7) and nd == nv)


_SP = {}


def same_panel(k, h, thr=0.8):
    """12/01 第二輪抽樣：剩下的誤判多是「跨在兩片面板接縫上」→ 外環（r+1.5～r+3.5）至少 thr 落在同一片面板多邊形內、內盤全部在面板內。"""
    if not _SP:
        _SP["d"] = panels()
    d, keys, sel, by = _SP["d"]
    P = np.array(sel[k][int(h[6])]["points"], np.float32); r = h[2]
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    out = [(h[0] + rr * np.cos(a), h[1] + rr * np.sin(a)) for rr in (r + 1.5, r + 2.5, r + 3.5) for a in ang]
    inn = [(h[0] + rr * np.cos(a), h[1] + rr * np.sin(a)) for rr in (0.0, max(r - 1.5, 0.5)) for a in ang]
    fo = np.mean([cv2.pointPolygonTest(P, (float(x), float(y)), False) >= 0 for x, y in out])
    fi = np.mean([cv2.pointPolygonTest(P, (float(x), float(y)), False) >= 0 for x, y in inn])
    return fo >= thr and fi >= 0.95


def sector_feats(G, fg, cx, cy, r):
    """外環 / 暗環各 8 扇區平均（只算前景）、內盤平均。"""
    R = r + 4; x0, y0 = int(round(cx)) - R, int(round(cy)) - R
    H, W = G.shape
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; d = np.hypot(yy, xx); ang = ((np.arctan2(yy, xx) + np.pi) // (np.pi / 4)) % 8
    ys, xs = np.clip(yy + int(round(cy)), 0, H - 1), np.clip(xx + int(round(cx)), 0, W - 1)
    g, f = G[ys, xs], fg[ys, xs] > 0
    def m(mask):
        mm = mask & f
        return float(g[mm].mean()) if mm.any() else np.nan
    inner = m(d <= r - 1.5)
    ring = [m((d >= r - 0.5) & (d <= r + 0.5) & (ang == s_)) for s_ in range(8)]
    outer = [m((d >= r + 1.5) & (d <= r + 3.5) & (ang == s_)) for s_ in range(8)]
    return inner, ring, outer


def load_hits(min_score=0.0, rule=True):
    hits = json.load(open(os.path.join(HERE, "fork3_marker_hits.json")))
    return {k: [h for h in v if h[3] >= min_score and (closed(h) or not rule)] for k, v in hits.items()}


def sheet(n, seed, min_score=0.0, tag="all"):
    hits = load_hits(min_score)
    items = [(k, h) for k, v in hits.items() for h in v]
    random.Random(seed).shuffle(items); items = items[:n]
    tiles = []
    for k, h in items:
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        cx, cy, R = int(h[0]), int(h[1]), 16
        t = np.zeros((2 * R, 2 * R, 3), np.uint8); y0, x0 = max(0, cy - R), max(0, cx - R)
        c = img[y0:cy + R, x0:cx + R]; t[y0 - (cy - R):y0 - (cy - R) + c.shape[0], x0 - (cx - R):x0 - (cx - R) + c.shape[1]] = c
        t = cv2.resize(t, (128, 128), interpolation=cv2.INTER_NEAREST)
        cv2.putText(t, "%.0f r%d %d/%d" % (h[3], h[2], h[4], h[5]), (2, 124), 0, 0.35, (0, 255, 0), 1)
        tiles.append(t)
    while len(tiles) % 8:
        tiles.append(np.zeros((128, 128, 3), np.uint8))
    g = np.concatenate([np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles), 8)], 0)
    p = os.path.join(SCR, "marker_sheet_%s_s%d.jpg" % (tag, seed)); cv2.imwrite(p, g); print("→", p, len(items))


def marker_list(min_inner=225.0):
    """最終規則（12/01 第三輪抽樣，依外環均勻度排序目視）：封閉環 + 內盤亮度 ≥ min_inner。
    方框 / C 形標記內部幾乎全白（內盤 229–247），圓形亮斑與跨接縫誤判內盤只有 150–210。回傳 [(影像, hit, 內盤)]。"""
    hits = load_hits(0)
    out = []
    for k, v in hits.items():
        if not v:
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        G = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); fg = (img.astype(np.int32).sum(2) >= 30).astype(np.float32)
        for h in v:
            inner = sector_feats(G, fg, h[0], h[1], h[2])[0]
            if inner >= min_inner:
                out.append((k, h, inner))
    return out


def stats(base, min_score=0.0):
    from fs_eval import color_hot
    d, keys, sel, by = panels()
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    t8 = json.load(open(os.path.join(HERE, "sq_marker_hits_f2_t8.json")))
    ML = [(k, h, i) for k, h, i in marker_list() if h[3] >= min_score]
    in8 = {(k, int(h[6])) for k, h, i in ML if any(np.hypot(h[0] - q[0], h[1] - q[1]) <= 6 for q in t8.get(k, []))}
    P = {}
    for k, h, i in ML:
        P[(k, int(h[6]))] = max(P.get((k, int(h[6])), 0), h[3])
    near8 = len(in8)
    _SP["in8"] = in8
    sel_ = [x for x in P if x in cur]; un = [x for x in P if x not in cur]
    print("min_score %.0f：有標記面板 %d｜已是 hotspot %d（%.0f%%）｜未選 %d（對到提交框 %d）｜標記和主線低門檻方框 t8 重疊（6 px 內）%d" % (
        min_score, len(P), len(sel_), 100 * len(sel_) / max(len(P), 1), len(un), sum(1 for x in un if x in kj2obj), near8))
    return P, cur, kj2obj, S


def build(k, base, min_score):
    P, cur, kj2obj, S = stats(base, min_score)
    # 和主線低門檻方框（sq_marker_hits_f2_t8.json）重複的面板不加（那是主線下一個候選的範圍）
    un = sorted([x for x in P if x not in cur and x in kj2obj and x not in _SP.get("in8", set())], key=lambda x: -P[x])[:k]
    reasons = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj2obj[x]])
    reason = reasons.most_common(1)[0][0]
    for x in un:
        kk, i = kj2obj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    name = base.replace(".json", "_MK%d.json" % len(un)); path = os.path.join(ROOT, name)
    if os.path.exists(path):
        raise SystemExit("檔名已存在，不覆蓋：" + name)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）新增 %d" % (name, hashlib.sha256(open(path, "rb").read()).hexdigest().upper(), len(un)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    cmd = sys.argv[1]
    if cmd == "scan":
        scan(float(o.get("di", 12)), float(o.get("do", 10)))
    elif cmd == "sheet":
        sheet(int(o.get("n", 48)), int(o.get("seed", 0)), float(o.get("min_score", 0)), o.get("tag", "all"))
    elif cmd == "stats":
        for ms in [float(x) for x in o.get("min_score", "0,15,20,30").split(",")]:
            stats(o.get("base", BASE), ms)
    else:
        build(int(o["k"]), o.get("base", BASE), float(o.get("min_score", 0)))
