# -*- coding: utf-8 -*-
"""[fork-3] 12/02：還沒被抓到的「完整方框」（主線交辦；全自動規則）。
現有方框（sq_marker / sq_filter2 / sq_cnn）要求框內很亮（≥ 200 / 225）、尺寸 7–13 → 可能漏掉：
  (1) 更小（5–6 px）或更大（12–16 px）的方框；(2) 紫 / 暗色面板上對比低的方框；(3) 框內有黑點 / 符號、中心不亮的方框。
已知陷阱：被面板邊切半的「C」形（HN9）幾乎全假 → 這裡只收「四邊完整」的方框（每一邊框外都必須比框線亮）。
偵測（灰階 = cv2 BGR→GRAY）：外框邊長 s ∈ {5, …, 16}，每邊框線 = 最外兩條 1 px 線平均的較暗者；框外帶 = 外側 2–3 px；
  框內帶 = 內縮 2 px 的方框區域（s ≥ 9 時扣掉中心，避免黑點拉低）。
  條件（四邊都要）：框外 − 框線 ≥ max(6, 6% × 框外) 且 框內帶 − 框線 ≥ max(6, 6% × 框內帶)；
  分數 = min_k min(框外_k − 框線_k, 框內帶 − 框線_k) / max(框內帶, 30)（相對對比，暗面板也適用）。
  各尺寸取最大、7×7 非極大值抑制；中心須在彩色面板多邊形內；中心半徑 4 px 內有暗縫（灰階 < 40）者排除；
  排除已有方框（sq_cnn_hits_r2_f.json、sq_marker_hits_f2_t8.json）中心 6 px 內。
分類：C1 尺寸 5–6 或 ≥ 12；C2 暗 / 低對比（框外平均 < 170 或框內帶 < 200，且不屬 C1）；C3 中心暗（s ≥ 9、中心 < 框內帶 − 15，且不屬 C1 / C2）；
      C0 其他（一般尺寸、亮，現有方法漏掉的）。
用法：python fork3_sq2.py scan [rel=0.10]
      python fork3_sq2.py sheet cls=C1 [n=48] [seed=0]
      python fork3_sq2.py stats [base=…GTPU80RM10.json]
      python fork3_sq2.py build cls=C1,C2 [base=…]   → <base>_MK2_<N>.json（只加；檔名存在就停止）
"""
import collections, hashlib, json, os, random, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SCR = r"C:\Users\admin\AppData\Local\Temp\claude\88a38d2c849132b2\7ea15a75-ed38-446f-a3c0-79c6363d476b\scratchpad"
BASE = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10.json"
OUT = os.path.join(HERE, "fork3_sq2_hits.json")


def square_maps(G, s):
    H, W = G.shape
    Cx = np.pad(np.cumsum(G, 1), ((0, 0), (1, 0))); Cy = np.pad(np.cumsum(G, 0), ((1, 0), (0, 0)))
    I = cv2.integral(G)
    ys, xs = np.mgrid[4:H - s - 4, 4:W - s - 4]
    def hm(y, x0, x1):
        return (Cx[y, x1] - Cx[y, x0]) / np.maximum(x1 - x0, 1)
    def vm(x, y0, y1):
        return (Cy[y1, x] - Cy[y0, x]) / np.maximum(y1 - y0, 1)
    def box(y0, x0, y1, x1):
        return (I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]), np.maximum((y1 - y0) * (x1 - x0), 1)
    a0, a1 = xs + 1, xs + s - 1; b0, b1 = ys + 1, ys + s - 1
    ring = [np.minimum(hm(ys, a0, a1), hm(ys + 1, a0, a1)), np.minimum(hm(ys + s - 1, a0, a1), hm(ys + s - 2, a0, a1)),
            np.minimum(vm(xs, b0, b1), vm(xs + 1, b0, b1)), np.minimum(vm(xs + s - 1, b0, b1), vm(xs + s - 2, b0, b1))]
    out = [(hm(ys - 2, a0, a1) + hm(ys - 3, a0, a1)) / 2, (hm(ys + s + 1, a0, a1) + hm(ys + s + 2, a0, a1)) / 2,
           (vm(xs - 2, b0, b1) + vm(xs - 3, b0, b1)) / 2, (vm(xs + s + 1, b0, b1) + vm(xs + s + 2, b0, b1)) / 2]
    S_in, A_in = box(ys + 2, xs + 2, ys + s - 2, xs + s - 2)
    if s >= 9:
        S_c, A_c = box(ys + 4, xs + 4, ys + s - 4, xs + s - 4)
        inb = (S_in - S_c) / np.maximum(A_in - A_c, 1); cen = S_c / A_c
    else:
        inb = S_in / A_in; cen = inb
    ok = np.ones(ys.shape, bool); sc = np.full(ys.shape, np.inf)
    for r, o in zip(ring, out):
        ok &= (o - r >= np.maximum(6, 0.06 * o)) & (inb - r >= np.maximum(6, 0.06 * inb))
        sc = np.minimum(sc, np.minimum(o - r, inb - r))
    rel = np.where(ok, sc / np.maximum(inb, 30), -1)
    return ys, xs, rel, inb, cen, np.mean(out, 0)


def scan(relmin):
    import color_base
    d, keys, sel, by = color_base.load()
    E1 = json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))); E2 = json.load(open(os.path.join(HERE, "sq_marker_hits_f2_t8.json")))
    yy, xx = np.mgrid[-4:5, -4:5]; disk = (yy ** 2 + xx ** 2) <= 16
    hits = {}; n_ex = n_seam = 0
    for k in sorted(by):
        im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
        G = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32); H, W = G.shape
        best = np.full((H, W), -1.0, np.float32); info = np.zeros((H, W, 4), np.float32)
        for s in range(5, 17):
            ys, xs, rel, inb, cen, out = square_maps(G, s)
            cy, cx = ys + s // 2, xs + s // 2
            upd = rel > best[cy, cx]
            best[cy[upd], cx[upd]] = rel[upd]
            info[cy[upd], cx[upd]] = np.stack([np.full(upd.sum(), s), inb[upd], cen[upd], out[upd]], 1)
        mx = cv2.dilate(best, np.ones((7, 7), np.uint8))
        Y, X = np.where((best == mx) & (best >= relmin))
        polys = {j: np.asarray(sel[k][j]["points"], np.float32) for j in by[k]}
        gp = cv2.copyMakeBorder(G, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        res = []
        for y, x in zip(Y, X):
            if any(np.hypot(x - q[0], y - q[1]) <= 6 for q in E1.get(k, [])) or any(np.hypot(x - q[0], y - q[1]) <= 6 for q in E2.get(k, [])):
                n_ex += 1; continue
            if (gp[y + 4:y + 13, x + 4:x + 13][disk] < 40).any():
                n_seam += 1; continue
            js = [j for j, P in polys.items() if cv2.pointPolygonTest(P, (float(x), float(y)), False) >= 0]
            if not js:
                continue
            s, inb, cen, out = info[y, x]
            c = "C1" if s <= 6 or s >= 12 else ("C2" if out < 170 or inb < 200 else ("C3" if s >= 9 and cen < inb - 15 else "C0"))
            res.append([int(x), int(y), int(s), round(float(best[y, x]), 3), round(float(inb), 1), round(float(cen), 1), round(float(out), 1), js[0], c])
        hits[k] = res
    json.dump(hits, open(OUT, "w"))
    allh = [h for v in hits.values() for h in v]
    print("新方框候選 %d（%d 張圖）；排除已有方框 6 px 內 %d、暗縫 %d；分類 %s；尺寸 %s" % (
        len(allh), sum(1 for v in hits.values() if v), n_ex, n_seam, dict(collections.Counter(h[8] for h in allh)),
        dict(sorted(collections.Counter(h[2] for h in allh).items()))))


def load(cls=None, relmin=0.0):
    H = json.load(open(OUT))
    return [(k, h) for k, v in H.items() for h in v if (cls is None or h[8] in cls) and h[3] >= relmin]


def sheet(cls, n, seed, relmin):
    items = load(cls, relmin); random.Random(seed).shuffle(items); items = items[:n]
    tiles = []
    for k, h in items:
        im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
        cx, cy, R = h[0], h[1], 16; t = np.zeros((2 * R, 2 * R, 3), np.uint8)
        y0, x0 = max(0, cy - R), max(0, cx - R); c = im[y0:cy + R, x0:cx + R]
        t[y0 - (cy - R):y0 - (cy - R) + c.shape[0], x0 - (cx - R):x0 - (cx - R) + c.shape[1]] = c
        t = cv2.resize(t, (128, 128), interpolation=cv2.INTER_NEAREST)
        cv2.putText(t, "s%d %.2f i%.0f" % (h[2], h[3], h[4]), (2, 124), 0, 0.35, (0, 255, 0), 1)
        tiles.append(t)
    while len(tiles) % 8:
        tiles.append(np.zeros((128, 128, 3), np.uint8))
    g = np.concatenate([np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles), 8)], 0)
    p = os.path.join(SCR, "sq2_%s_r%.2f_s%d.jpg" % ("".join(cls), relmin, seed)); cv2.imwrite(p, g); print("→", p, len(items), "/ 全部", len(load(cls, relmin)))


def stats(base, cls, relmin):
    import color_base
    from fs_eval import color_hot
    d, keys, sel, by = color_base.load()
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    P = {}
    for k, h in load(cls, relmin):
        P[(k, int(h[7]))] = max(P.get((k, int(h[7])), 0), h[3])
    un = [x for x in P if x not in cur and x in kj2obj and d[x[0]][x[1]]["conf"] >= 0.65]
    print("%s rel ≥ %.2f：新方框面板 %d｜已是 hotspot %d（%.0f%%）｜未選（信心 ≥ .65、對到提交框）%d" % (
        ",".join(cls), relmin, len(P), sum(x in cur for x in P), 100 * sum(x in cur for x in P) / max(len(P), 1), len(un)))
    return P, un, S, cur, kj2obj


def build(base, cls, relmin):
    P, un, S, cur, kj2obj = stats(base, cls, relmin)
    name = base.replace(".json", "_MK2_%d.json" % len(un)); path = os.path.join(ROOT, name)
    if os.path.exists(path):
        raise SystemExit("檔名已存在，不覆蓋：" + name)
    reason = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj2obj[x]]).most_common(1)[0][0]
    for x in sorted(un, key=lambda x: -P[x]):
        kk, i = kj2obj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）新增 %d" % (name, hashlib.sha256(open(path, "rb").read()).hexdigest().upper(), len(un)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    cmd = sys.argv[1]; cls = o.get("cls", "C0,C1,C2,C3").split(","); relmin = float(o.get("rel", 0.10))
    if cmd == "scan":
        scan(relmin)
    elif cmd == "sheet":
        sheet(cls, int(o.get("n", 48)), int(o.get("seed", 0)), relmin)
    elif cmd == "stats":
        for c in [[x] for x in cls]:
            stats(o.get("base", BASE), c, relmin)
    else:
        build(o.get("base", BASE), cls, relmin)
