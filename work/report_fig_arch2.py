# -*- coding: utf-8 -*-
"""報告架構圖第 2 版（12/10）：論文方法圖風格（Times 字型、上下 (a)(b) 兩部分、虛線放大框、堆疊卡片、底部圖例）。
圖中的影像、分數圖、選片結果全部是真的：test_280（彩色 IR），四個版本的 DLLP-CNN 分數，MH110 → RA20 的加 / 刪面板。
輸出 report/fig_architecture_v2.{png,pdf}
用法：python work/report_fig_arch2.py
"""
import json, os, sys
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(ROOT, "report"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)
for f in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
    font_manager.fontManager.addfont(os.path.join(r"C:\Windows\Fonts", f))
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "mathtext.fontset": "stix", "pdf.fonttype": 42})
K = "test/IR/image/test_280.jpg"
BACK = ["test/IR/image/test_126.jpg", "test/IR/image/test_484.jpg", "test/IR/image/test_128.jpg"]   # 疊在後面的影像（都有加 / 刪）
BASE = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL_MH110"
FINAL = BASE + "_CNNADD10_CNNRM10_SEGB_R1120_ENSA0R30_RA20"
INK = "#111111"; FILL = "#F3F3F3"; HI = "#A8D8E4"; PEACH = "#FCE9DA"; CARD = "#E9F2E1"; CARD_E = "#35A853"; STRIP = "#DCEAF4"
PURPLE = "#5B2C9F"; BLUE = "#1F3FD0"; KEEP = "#7DBE6E"; DROP = "#E39A94"; HOT = "#E5352B"; CUT = "#1F8FE0"
CM = matplotlib.colormaps["viridis"]


# ---------------------------------------------------------------- 資料
def load():
    import color_base
    from fs_eval import color_hot
    d, keys, sel, by = color_base.load(); idx = {x: n for n, x in enumerate(keys)}
    img = cv2.cvtColor(cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *K.split("/")), np.uint8), 1), cv2.COLOR_BGR2RGB)
    quad = {j: np.asarray(sel[K][j]["points"], np.float32) for j in by[K]}
    sc = []
    for f in ("dllp_cnn_scores.json", None, "dllp_cnn2_scores.json", "dllp_cnn3_scores.json"):
        if f is None:
            v = np.load(os.path.join(HERE, "dllp_cnn_val.npy")); sc.append({j: float(v[idx[(K, j)]]) for j in by[K]})
        else:
            s = json.load(open(os.path.join(HERE, f)))[K]; sc.append({j: s[str(j)] for j in by[K]})
    h = lambda f: color_hot(json.load(open(os.path.join(ROOT, f + ".json"), encoding="utf-8")), d, sel, by)[0]
    A, Z = h(BASE), h(FINAL); s1 = json.load(open(os.path.join(HERE, "dllp_cnn_scores.json"))); g = lambda x: s1[x[0]][str(x[1])]
    rd = lambda k: cv2.cvtColor(cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1), cv2.COLOR_BGR2RGB)
    cut = lambda xs: [crop(rd(k), np.asarray(sel[k][j]["points"], np.float32)) for k, j in xs]
    un = sorted(x for x in keys if x not in A and x not in Z)
    bags = [cut(sorted(Z - A, key=lambda x: -g(x))[:5]), cut(sorted(A - Z, key=g)[:5]), cut(un[500::3100][:5])]   # B+ 實際加入、B- 實際刪除、U 未選
    one = lambda S, k=K: {j for q, j in S if q == k}
    back = []
    for k in BACK:
        q = {j: np.asarray(sel[k][j]["points"], np.float32) for j in by[k]}; m = rd(k)
        a, z = one(A, k), one(Z, k); hot = lambda S, extra=(): outline(m, q, [(sorted(S), HOT, 5)] + list(extra), 0.9)
        back.append((m, hot(a), hot(z, [(sorted(z - a), "#39FF14", 7), (sorted(a - z), CUT, 7)])))
    return img, quad, sc, one(A), one(Z), bags, back


def score_map(img, quad, s):
    m = np.full(img.shape, 18, np.uint8)
    for j, q in quad.items():
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], tuple(int(255 * c) for c in CM(s[j])[:3]))
    return m


def outline(img, quad, groups, dim=1.0):
    m = (img.astype(np.float32) * dim).astype(np.uint8).copy()
    for js, col, t in groups:
        c = tuple(int(255 * v) for v in matplotlib.colors.to_rgb(col))
        for j in js:
            cv2.polylines(m, [np.round(quad[j]).astype(np.int32)], True, c, t, cv2.LINE_AA)
    return m


def crop(img, q):
    x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int)
    c = img[max(y0, 0):y1, max(x0, 0):x1]
    if c.shape[0] < c.shape[1]:
        c = np.rot90(c)
    return cv2.resize(np.ascontiguousarray(c), (64, 96), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- 繪圖元件
def rb(ax, x, y, w, h, t="", fc=FILL, ec=INK, lw=0.8, fs=9.2, r=0.45, rot=0, z=5, ls="-", color=INK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%g" % r, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if t:
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, rotation=rot, color=color, zorder=z + 1, linespacing=1.1,
                fontweight="bold" if bold else "normal")


def ar(ax, pts, lw=0.9, color=INK, ls="-", z=4, head=True):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_joinstyle="miter", solid_capstyle="butt")
    if head:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]; n = max(np.hypot(x1 - x0, y1 - y0), 1e-6); u = ((x1 - x0) / n, (y1 - y0) / n); L_, w_ = 0.62, 0.24
        b = (x1 - u[0] * L_, y1 - u[1] * L_)
        ax.add_patch(Polygon([(x1, y1), (b[0] - u[1] * w_, b[1] + u[0] * w_), (b[0] + u[1] * w_, b[1] - u[0] * w_)], closed=True, fc=color, ec=color, lw=0.3, zorder=z + 0.1))


def im(ax, a, x, y, w, h, z=5, ec="#333333", lw=0.5):
    ax.imshow(a, extent=(x, x + w, y, y + h), zorder=z, aspect="auto", interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=lw, zorder=z + 0.1))


def tight(a):
    """裁掉四周沒有面板的黑邊（只影響顯示）。"""
    m = a.max(2) > 60; ys = np.where(m.mean(1) > 0.15)[0]; xs = np.where(m.mean(0) > 0.15)[0]
    return a[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def stack(ax, imgs, x, y, w, off, z=5):
    """影像堆疊：imgs[0] 在最前面，其餘依序往右上錯開；每張留白邊，黑底影像才分得開。"""
    h = w * 512 / 640; n = len(imgs)
    for q in range(n - 1, -1, -1):
        a, b, e, zz = x + q * off, y + q * off, 0.09, z + (n - q) * 0.2
        ax.add_patch(Rectangle((a - e, b - e), w + 2 * e, h + 2 * e, fc="white", ec="#555555", lw=0.6, zorder=zz))
        ax.imshow(tight(imgs[q]), extent=(a, a + w, b, b + h), zorder=zz + 0.05, aspect="auto", interpolation="lanczos")
    return x + w + (n - 1) * off + 0.09, y + h + (n - 1) * off + 0.09      # 右緣、上緣


def op(ax, x, y, s, r=0.62, fs=10, z=7):
    ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=0.9, zorder=z))
    if s == "+":
        ax.plot([x - r, x + r], [y, y], color=INK, lw=0.9, zorder=z + 0.1); ax.plot([x, x], [y - r, y + r], color=INK, lw=0.9, zorder=z + 0.1)
    else:
        ax.text(x, y - 0.03, s, ha="center", va="center", fontsize=fs, fontweight="bold", zorder=z + 0.1)


def main():
    img, quad, sc, prev, fin, rowsC, back = load()
    added, removed = sorted(fin - prev), sorted(prev - fin); print("test_280 加", added, "刪", removed, "最終", len(fin))

    W, H = 54.0, 39.2
    SC = float(os.environ.get('FIG_SCALE', 5))            # 報告內文版用 FIG_SCALE=6.2（字相對放大），檔名加 _report
    fig = plt.figure(figsize=(W / SC, H / SC)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # ======================================================== (a) 左：主流程
    cx, bw, bh = 8.1, 6.4, 1.45
    _, top = stack(ax, [img] + [b[0] for b in back[:2]], cx - 2.4, 21.2, 4.2, 0.32)
    ys = [26.15, 28.65, 31.15, 33.75]
    labs = ["YOLO11-seg / OBB", "Geometry Refinement", "Structural Rules", "Hotspot Selection"]
    ar(ax, [(cx, top), (cx, ys[0])])
    for i, (y, t) in enumerate(zip(ys, labs)):
        hi = i == 3
        rb(ax, cx - bw / 2, y, bw, bh + (0.25 if hi else 0), t, fc=HI if hi else FILL, fs=9.2)
        if i:
            ar(ax, [(cx, ys[i - 1] + bh), (cx, y)])
    ar(ax, [(cx, ys[3] + bh + 0.25), (cx, 36.45 - 0.0)]); op(ax, cx, 37.05, "C", fs=8.6)
    ar(ax, [(cx + 0.62, 37.05), (cx + 1.55, 37.05)]); ax.text(cx + 1.7, 37.05, "Output", ha="left", va="center", fontsize=8.8)
    rb(ax, 0.6, 33.75, 3.2, 2.55, "Crack /\nGray-IR\nHeads", fs=8.2)
    ar(ax, [(cx, 32.95), (2.2, 32.95), (2.2, 33.75)]); ar(ax, [(2.2, 36.3), (2.2, 37.05), (cx - 0.62, 37.05)])
    # 放大框
    fx, fy, fw, fh = 15.2, 21.9, 38.2, 16.6
    ax.add_patch(FancyBboxPatch((fx, fy), fw, fh, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=INK, lw=0.9, ls=(0, (4, 2.4)), zorder=2))
    for p, q in [((cx + bw / 2, ys[3] + bh + 0.25), (fx, fy + fh - 0.3)), ((cx + bw / 2, ys[3]), (fx, fy + 0.3))]:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=0.8, ls=(0, (4, 2.4)), zorder=1)
    rows = [35.3, 30.75, 26.2]
    names = ["$\\mathcal{B}^{+}$", "$\\mathcal{B}^{-}$", "$\\mathcal{U}$"]; subs = ["added", "removed", "unlabeled"]
    px, pw = 30.4, 11.4
    rb(ax, px, 24.2, pw, 13.2, fc=PEACH, r=0.5)
    ax.add_patch(FancyBboxPatch((px + 0.45, 26.35), pw - 0.9, 10.2, boxstyle="round,pad=0,rounding_size=0.4", fc="none", ec=INK, lw=0.7, ls=(0, (3, 2)), zorder=6))
    eq = [("$z_i=f_{\\theta}(x_i)$", 34.5), ("$p_i=\\sigma(w^{\\mathsf{T}}z_i+b)$", 31.45), ("$\\theta\\leftarrow\\theta-\\eta\\,\\nabla_{\\theta}\\,\\mathcal{L}$", 28.4)]
    for t, y in eq:
        ax.text(px + pw / 2, y, t, ha="center", va="center", fontsize=12, zorder=7)
    ax.text(px + pw / 2, 25.25, "ResNet-18 (shared weights)", ha="center", va="center", fontsize=9.4, zorder=7)
    tgt = [("$r^{+}$", "#BFE0B4"), ("$r^{-}$", "#F3C4BF"), ("$0.03$", "#DDDDDD")]
    for y, n, s, cs, (tt, tc) in zip(rows, names, subs, rowsC, tgt):
        for q in range(3):
            im(ax, cs[2 - q], 17.5 + q * 0.42, y - 1.15 - q * 0.36 + 0.3, 1.55, 2.2, z=5 + q)
        ax.text(16.4, y + 0.35, n, ha="center", va="center", fontsize=12.5); ax.text(16.45, y - 0.85, s, ha="center", va="center", fontsize=7.2, style="italic")
        ar(ax, [(20.1, y), (21.0, y)])
        rb(ax, 21.0, y - 1.45, 1.15, 2.9, "Resize", rot=90, fs=8.6, r=0.2)
        ar(ax, [(22.15, y), (23.0, y)])
        for q, t in enumerate(cs[:2]):
            im(ax, t, 23.0 + q * 1.22, y - 0.85, 1.14, 1.7)
        ax.text(26.15, y, "$\\cdots$", ha="center", va="center", fontsize=12)
        im(ax, cs[3], 26.85, y - 0.85, 1.14, 1.7); im(ax, cs[4], 28.07, y - 0.85, 1.14, 1.7)
        ar(ax, [(29.25, y), (px, y)])
        ar(ax, [(px + pw, y), (42.7, y)])
        rb(ax, 42.7, y - 1.45, 1.15, 2.9, "Mean", rot=90, fs=8.6, r=0.2)
        ar(ax, [(43.85, y), (45.9, y)]); ax.text(44.8, y + 0.72, "$\\bar{p}$", ha="center", va="center", fontsize=10.5)
        rb(ax, 45.9, y - 1.45, 1.15, 2.9, "BCE", rot=90, fs=8.6, r=0.2)
        ar(ax, [(49.0, y), (47.05, y)])
        ax.add_patch(Rectangle((49.0, y - 0.95), 2.9, 1.9, fc=tc, ec=INK, lw=0.7, zorder=5)); ax.text(50.45, y, tt, ha="center", va="center", fontsize=11.5, zorder=6)
    ax.text(50.45, 37.35, "target rate", ha="center", va="center", fontsize=8.2, style="italic")
    ax.text(50.45, 32.95, "measured on\nleaderboard", ha="center", va="center", fontsize=7.6, style="italic", color=PURPLE, linespacing=1.0)
    ax.text(50.45, 24.45, "prior", ha="center", va="center", fontsize=7.6, style="italic", color=PURPLE)
    ax.text(fx + fw / 2 - 0.2, 22.95, "Deep Learning from Label Proportions (DLLP):   $\\mathcal{L}=\\mathcal{L}_{bag}+0.5\\,\\mathcal{L}_{inst}+0.2\\,\\mathcal{L}_{prior}$", ha="center", va="center", fontsize=9.8)
    ax.text(W / 2, 20.7, "(a) Overall pipeline and DLLP-CNN", ha="center", va="center", fontsize=10.5)
    ax.plot([0.6, W - 0.6], [19.75, 19.75], color=INK, lw=0.8, ls=(0, (5, 3)))

    # ======================================================== (b) 排行榜分段選片
    prev_img = outline(img, quad, [(sorted(prev), HOT, 5)], 0.8)
    fin_img = outline(img, quad, [(sorted(fin), HOT, 5), (added, "#39FF14", 7), (removed, CUT, 7)], 0.8)
    right, top = stack(ax, [prev_img] + [b[1] for b in back], 0.7, 8.75, 4.75, 0.42); ax.text(3.1, 7.85, "$S_{t-1}$", ha="center", va="center", fontsize=11)
    ar(ax, [(right, 11.0), (7.7, 11.0)]); rb(ax, 7.7, 8.7, 1.25, 4.6, "DLLP-CNN", rot=90, fs=8.8, r=0.2)
    my = [14.95, 11.55, 8.15, 4.75]; mn = ["v1", "v1 (held-out)", "v2", "v3"]
    for y, s, n in zip(my, sc, mn):
        im(ax, score_map(img, quad, s), 10.5, y, 3.3, 2.5)
        ar(ax, [(8.95, 11.0), (9.7, 11.0), (9.7, y + 1.25), (10.5, y + 1.25)]); ax.text(12.15, y - 0.42, n, ha="center", va="center", fontsize=7.6)
    # 堆疊卡片
    X0, Y0, CW, CH = 18.4, 4.0, 22.8, 12.4
    for q in (3, 2, 1, 0):
        ax.add_patch(FancyBboxPatch((X0 - q * 0.75, Y0 + q * 0.75), CW, CH, boxstyle="round,pad=0,rounding_size=0.5", fc=CARD, ec=CARD_E, lw=1.0, zorder=6 - q * 0.1))
    for q in (3, 2, 1):
        ax.text(X0 - q * 0.75 + CW - 0.3, Y0 + q * 0.75 + CH - 0.37, "Round $t-%d$" % q, ha="right", va="center", fontsize=7.4, color=BLUE, zorder=6 - q * 0.1 + 0.05)
    ax.text(X0 + CW - 0.35, Y0 + CH - 0.6, "Round $t$", ha="right", va="center", fontsize=9, color=BLUE, zorder=8)
    for y in my:
        ar(ax, [(13.8, y + 1.25), (14.9, y + 1.25), (14.9, 11.0), (X0 - 0.0, 11.0)], z=6.5, head=(y == my[-1]))
    # 卡片上半：排序 → 巢狀檔 → 上傳
    ax.text(X0 + 0.5, 15.65, "Rank by consensus", ha="left", va="center", fontsize=8.4, zorder=8, color=PURPLE)
    bx, u = X0 + 2.35, 0.142
    vals = sorted((min(s[j] for s in sc) for j in quad), reverse=True)
    for q in range(60):
        ax.add_patch(Rectangle((bx + q * u, 14.1), u, 0.8, fc=CM(1 - q / 70), ec="none", zorder=8))
    ax.add_patch(Rectangle((bx, 14.1), 60 * u, 0.8, fc="none", ec=INK, lw=0.5, zorder=8.1))
    files = [("$F_1$", [(0, 10, KEEP)]), ("$F_2$", [(0, 10, KEEP), (10, 40, DROP)]), ("$F_3$", [(0, 10, KEEP), (10, 40, DROP), (40, 60, KEEP)])]
    for (n, seg), y in zip(files, (12.95, 11.85, 10.75)):
        ax.text(X0 + 1.75, y + 0.35, n, ha="center", va="center", fontsize=10, zorder=8)
        for a, b, c in seg:
            ax.add_patch(Rectangle((bx + a * u, y), (b - a) * u, 0.75, fc=c, ec="white", lw=0.7, zorder=8))
    for a, b, t in [(0, 10, "94%"), (10, 40, "15%"), (40, 60, "55%")]:
        ax.text(bx + (a + b) / 2 * u, 11.1, t, ha="center", va="center", fontsize=7.6, zorder=8.2)
    ax.text(bx + 30 * u, 10.2, "measured true rate of each segment", ha="center", va="center", fontsize=7.4, style="italic", zorder=8)
    ex = bx + 60 * u
    ar(ax, [(ex + 0.2, 11.97), (X0 + 12.15, 11.97)], z=8); rb(ax, X0 + 12.15, 11.2, 3.0, 1.55, "Submit", fs=9.0, z=8)
    ar(ax, [(X0 + 15.15, 11.97), (X0 + 16.3, 11.97)], z=8); op(ax, X0 + 16.95, 11.97, "$-$", z=8)
    ax.text(X0 + 16.95, 13.3, "$\\Delta h$", ha="center", va="center", fontsize=10.5, zorder=8); ax.text(X0 + 13.65, 13.55, "nested files", ha="center", va="center", fontsize=8.0, style="italic", zorder=8)
    # 卡片下半：分段檢定
    rb(ax, X0 + 0.5, 4.5, CW - 1.0, 4.7, fc=STRIP, r=0.35, lw=0.7, z=7.5)
    ax.text(X0 + 0.95, 5.15, "Segment Test", ha="left", va="center", fontsize=9, color=PURPLE, zorder=8.2)
    ar(ax, [(X0 + 16.95, 11.35), (X0 + 16.95, 9.55), (X0 + 5.9, 9.55), (X0 + 5.9, 8.75)], z=8.3)
    rb(ax, X0 + 1.1, 5.85, 9.8, 2.9, fc=PEACH, ec="none", r=0.3, z=8)
    ax.text(X0 + 6.0, 7.98, "$r^{+}=(\\Delta h+0.0003k)\\,/\\,0.00085k$", ha="center", va="center", fontsize=9.4, zorder=9)
    ax.text(X0 + 6.0, 6.65, "$r^{-}=(0.00035k-\\Delta h)\\,/\\,0.00085k$", ha="center", va="center", fontsize=9.4, zorder=9)
    ar(ax, [(X0 + 10.9, 7.3), (X0 + 12.0, 7.3)], z=8.4)
    rb(ax, X0 + 12.0, 5.75, 1.15, 3.1, "Keep if", rot=90, fs=8.4, r=0.2, z=8.4)
    ar(ax, [(X0 + 13.15, 7.3), (X0 + 14.2, 7.3)], z=8.4)
    ax.text(X0 + 14.4, 8.0, "$r^{+}>0.35$", ha="left", va="center", fontsize=9.6, zorder=9); ax.text(X0 + 14.4, 6.6, "$r^{-}<0.41$", ha="left", va="center", fontsize=9.6, zorder=9)
    ar(ax, [(X0 + 18.1, 7.3), (X0 + CW, 7.3)], z=8.4, head=False)
    # 輸出：保留的加片 / 刪片
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    def only(js, col):
        m = (gray * 0.45).astype(np.uint8)
        for j in js:
            t = np.zeros(m.shape[:2], np.uint8); cv2.fillPoly(t, [np.round(quad[j]).astype(np.int32)], 1); m[t > 0] = img[t > 0]
        return outline(m, quad, [(js, col, 7)])
    oy = [13.0, 6.05]
    im(ax, only(added, "#39FF14"), 43.0, oy[0], 3.5, 2.65); im(ax, only(removed, CUT), 43.0, oy[1], 3.5, 2.65)
    ax.text(44.75, oy[0] - 0.5, "kept additions", ha="center", va="center", fontsize=7.8); ax.text(44.75, oy[1] - 0.5, "kept removals", ha="center", va="center", fontsize=7.8)
    for y in oy:
        ar(ax, [(X0 + CW, 7.3), (42.05, 7.3), (42.05, y + 1.32), (43.0, y + 1.32)])
    ar(ax, [(46.5, oy[0] + 1.32), (47.0, oy[0] + 1.32), (47.0, 11.0), (47.83, 11.0)]); ar(ax, [(46.5, oy[1] + 1.32), (48.45, oy[1] + 1.32), (48.45, 10.38)])
    op(ax, 48.45, 11.0, "+"); ar(ax, [(49.07, 11.0), (49.85, 11.0)])
    stack(ax, [fin_img] + [b[2] for b in back], 49.95, 9.6, 3.05, 0.27); ax.text(51.5, 8.75, "$S_{t}$", ha="center", va="center", fontsize=11)
    ar(ax, [(4.2, top), (4.2, 19.05), (48.45, 19.05), (48.45, 11.62)], z=3)
    ax.text(W / 2, 2.95, "(b) Leaderboard-guided segment selection", ha="center", va="center", fontsize=10.5)
    # ======================================================== 圖例
    rb(ax, 4.0, 0.45, 46.0, 1.75, fc="white", r=0.25, lw=0.8)
    op(ax, 5.3, 1.32, "C", r=0.5, fs=7.6); ax.text(6.1, 1.32, "Merge classes", ha="left", va="center", fontsize=9, zorder=8)
    op(ax, 12.7, 1.32, "+", r=0.5); ax.text(13.5, 1.32, "Update selection", ha="left", va="center", fontsize=9, zorder=8)
    op(ax, 20.9, 1.32, "$-$", r=0.5, fs=9); ax.text(21.7, 1.32, "Score difference", ha="left", va="center", fontsize=9, zorder=8)
    for x, c, t in [(28.7, KEEP, "Kept"), (32.7, DROP, "Dropped")]:
        ax.add_patch(Rectangle((x, 0.97), 1.0, 0.7, fc=c, ec="none", zorder=7)); ax.text(x + 1.25, 1.32, t, ha="left", va="center", fontsize=9, zorder=7)
    for x, c, t in [(37.9, "#39FF14", "Added"), (42.2, CUT, "Removed"), (46.9, HOT, "Hotspot")]:
        ax.add_patch(Rectangle((x - 0.3, 0.97), 0.8, 0.7, fc="none", ec=c, lw=1.6, zorder=7)); ax.text(x + 0.7, 1.32, t, ha="left", va="center", fontsize=8.6, zorder=7)
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "fig_architecture_v2%s." % ("_report" if SC != 5 else "") + e), dpi=300 if SC == 5 else 450, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    print("→ report/fig_architecture_v2.png / .pdf")


if __name__ == "__main__":
    main()
