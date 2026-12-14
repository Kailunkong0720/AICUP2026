# -*- coding: utf-8 -*-
"""報告主架構圖（12/9，頂級會議風格：參考 ICCV / ECCV 架構圖排版——淺藍模組、灰底主幹、虛線放大面板與斜體標題、真實影像縮圖、圓形運算子）。
輸出 report/fig_architecture.{png,pdf}。全部影像來自測試集，面板裁切用 work/color_base 的面板外框。
用法：python work/report_fig_arch.py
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
for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "times.ttf", "timesi.ttf"):
    p = os.path.join(r"C:\Windows\Fonts", f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Arial:bold", "mathtext.fallback": "stix", "pdf.fonttype": 42})
BLUE_F, BLUE_E = "#DAE8F6", "#5B9BD5"
GRAY_F, GRAY_E = "#E7E6E6", "#A5A5A5"
PURP_F, PURP_E = "#E9DDF3", "#B48FD0"
GRN_F, GRN_E = "#DDEFD5", "#8CC26B"
LINE = "#7F7F7F"; TXT = "#262626"; DEEP = "#3A6EA5"
PASTEL = ["#F6D7C3", "#D4EAF7", "#F9E6B3", "#E3D3F0", "#D9EDD0", "#F4C7D6", "#CFE3E8"]
RD = lambda p: cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), 1), cv2.COLOR_BGR2RGB)
IMG = lambda m, f: RD(os.path.join(ROOT, "9_30_test_set", "test", m, "image", f))


def rbox(ax, x, y, w, h, kind="blue", text="", fs=8.2, ls="-", lw=1.0, r=0.28, italic=False, color=TXT, rot=0, z=2):
    fc, ec = {"blue": (BLUE_F, BLUE_E), "gray": (GRAY_F, GRAY_E), "purple": (PURP_F, PURP_E), "green": (GRN_F, GRN_E), "white": ("white", GRAY_E)}[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%g" % r, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, style="italic" if italic else "normal",
                rotation=rot, linespacing=1.25, zorder=z + 1)


def panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.45", fc="none", ec="#9A9A9A", lw=0.8, ls=(0, (4, 2.5)), zorder=1))
    ax.text(x + 0.3, y + h - 0.25, title, ha="left", va="top", fontsize=8.6, style="italic", color=TXT, zorder=3)


def path(ax, pts, color=LINE, lw=1.0, ls="-", head=True, z=1.5):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    if head:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ax.annotate("", xy=(x1, y1), xytext=(x0 + (x1 - x0) * 0.9, y0 + (y1 - y0) * 0.9),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=z)


def card(ax, img, x, y, w, h, n=2, d=0.22):
    for k in range(n, 0, -1):
        ax.add_patch(Rectangle((x + k * d, y - k * d), w, h, fc="white", ec="#8C8C8C", lw=0.6, zorder=2))
    ax.imshow(img, extent=(x, x + w, y, y + h), zorder=3, aspect="auto")
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#595959", lw=0.6, zorder=4))


def op(ax, x, y, s, r=0.42, fs=9):
    ax.add_patch(Circle((x, y), r, fc="white", ec=TXT, lw=1.0, zorder=4))
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, zorder=5)


def cube(ax, x, y, w, h, dep=0.35, base="#5B9BD5", hollow=False):
    """3D 長方體（特徵塊）：正面漸層、頂面 / 側面較淺 / 較深。"""
    c = np.array(matplotlib.colors.to_rgb(base))
    if hollow:
        ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=base, lw=1.2, zorder=3))
    else:
        g = np.linspace(0.55, 1.0, 64)[None, :, None] * (1 - c) + c
        ax.imshow(np.repeat(1 - g + c * 0 + (g - 1) * 0, 2, 0) if False else (c + (1 - c) * np.linspace(0.75, 0.15, 64)[None, :, None]).repeat(2, 0),
                  extent=(x, x + w, y, y + h), zorder=3, aspect="auto")
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=base, lw=0.8, zorder=4))
    top = [[x, y + h], [x + dep, y + h + dep], [x + w + dep, y + h + dep], [x + w, y + h]]
    side = [[x + w, y], [x + w + dep, y + dep], [x + w + dep, y + h + dep], [x + w, y + h]]
    ax.add_patch(Polygon(top, closed=True, fc=c + (1 - c) * 0.7, ec=base, lw=0.8, zorder=4))
    ax.add_patch(Polygon(side, closed=True, fc=c * 0.85 + 0.15 * (1 - c) * 0, ec=base, lw=0.8, zorder=4))


def panel_crops():
    """熱面板（12/4 ADD10，實測約 94% 真）與同圖 CNN 分數最低的一般面板交錯，裁成直立 96×64。"""
    import color_base
    d, keys, sel, by = color_base.load()
    SC = json.load(open(os.path.join(HERE, "dllp_cnn_scores.json")))
    hot = [("test/IR/image/test_146.jpg", 47), ("test/IR/image/test_080.jpg", 61), ("test/IR/image/test_109.jpg", 25)]
    cold = [(k, int(sorted(SC[k], key=lambda j: SC[k][j])[3])) for k in ("test/IR/image/test_280.jpg", "test/IR/image/test_020.jpg", "test/IR/image/test_138.jpg")]
    picks = [hot[0], cold[0], hot[1], cold[1], hot[2], cold[2]]
    out = []
    for k, j in picks:
        img = RD(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        p = np.asarray(sel[k][j]["points"], np.float32); x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
        c = img[max(y0, 0):y1, max(x0, 0):x1]
        if c.shape[0] < c.shape[1]:
            c = np.rot90(c)
        out.append(cv2.resize(np.ascontiguousarray(c), (64, 96), interpolation=cv2.INTER_AREA))
    return out


def main():
    W, H = 40.0, 19.0
    fig = plt.figure(figsize=(W / 4, H / 4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    # ---------------- 左：輸入與面板分割 ----------------
    ax.text(5.0, 18.25, "Panel Segmentation\n(YOLO11-seg / OBB)", ha="center", va="center", fontsize=8.6, linespacing=1.25)
    rbox(ax, 1.9, 13.3, 6.2, 3.6, "blue", ls=(0, (3, 2)), lw=1.1, r=0.45)
    for i, hh in enumerate([2.9, 2.35, 1.8, 1.25]):
        ax.add_patch(FancyBboxPatch((2.45 + i * 1.42, 15.1 - hh / 2), 1.0, hh, boxstyle="round,pad=0,rounding_size=0.12", fc=BLUE_E, ec="none", zorder=3))
    card(ax, IMG("EO", "test_080.jpg"), 2.3, 8.55, 4.6, 2.6)
    card(ax, IMG("IR", "test_003.jpg"), 0.55, 4.55, 3.5, 2.8)
    card(ax, IMG("IR", "test_280.jpg"), 5.0, 4.55, 3.5, 2.8)
    ax.text(4.6, 8.0, "EO (RGB)", ha="center", va="center", fontsize=7.6, style="italic")
    ax.text(2.3, 4.0, "Gray IR", ha="center", va="center", fontsize=7.6, style="italic")
    ax.text(6.75, 4.0, "Color IR (auto palette)", ha="center", va="center", fontsize=7.6, style="italic")
    ax.text(4.8, 2.75, "Multi-modal Test Images", ha="center", va="center", fontsize=9.2)
    path(ax, [(4.6, 11.45), (4.6, 13.3)])
    # ---------------- 中：主幹 ----------------
    ax.add_patch(FancyBboxPatch((10.6, 9.35), 10.4, 8.85, boxstyle="round,pad=0,rounding_size=0.5", fc="#F2F2F2", ec="none", zorder=0.5))
    ax.text(10.95, 17.85, "Geometry Refinement", ha="left", va="top", fontsize=8.0, style="italic", color="#595959")
    mx, mw, mh = 11.6, 8.4, 1.15
    mods = [(16.15, "blue", "Foreground Box Cropping"), (14.25, "blue", "Quad Corner Regression"),
            (12.35, "blue", "Per-panel Color Refinement"), (10.45, "gray", "Structural Rules (×18)")]
    for y, k, t in mods:
        rbox(ax, mx, y, mw, mh, k, t, fs=8.8)
    for (a, _, _), (b, _, _) in zip(mods[:-1], mods[1:]):
        path(ax, [(mx + mw / 2, a), (mx + mw / 2, b + mh)])
    path(ax, [(8.1, 15.1), (9.9, 15.1), (9.9, 16.72), (mx, 16.72)])
    # 類別判斷
    path(ax, [(mx + mw / 2, 10.45), (mx + mw / 2, 9.0)], head=False)
    ax.plot([12.85, 19.15], [9.0, 9.0], color=LINE, lw=1.0, zorder=1.5)
    heads = [(11.4, "gray", "Crack\nHead"), (14.55, "gray", "Gray Hotspot\nHead"), (17.7, "blue", "Color Hotspot\nHead")]
    for x, k, t in heads:
        path(ax, [(x + 1.45, 9.0), (x + 1.45, 8.2)])
        rbox(ax, x, 6.95, 2.9, 1.25, k, t, fs=7.9, lw=1.3 if k == "blue" else 1.0)
    rbox(ax, 11.4, 4.75, 9.2, 1.05, "gray", "Root-cause Text", fs=8.4)
    for x, _, _ in heads:
        path(ax, [(x + 1.45, 6.95), (x + 1.45, 5.8)])
    path(ax, [(16.0, 4.75), (16.0, 3.7)])
    rbox(ax, 13.6, 2.65, 4.8, 1.05, "white", "Submission JSON", fs=8.2)
    ax.text(16.0, 1.45, "Overall Architecture", ha="center", va="center", fontsize=9.2)
    # ---------------- 右上：彩色 hotspot 線索 ----------------
    panel(ax, 22.4, 13.15, 17.3, 5.6, "Color Hotspot Cues")
    crops = panel_crops()
    for i, c in enumerate(crops[:4]):
        ax.imshow(c, extent=(22.9 + i * 0.3, 22.9 + i * 0.3 + 1.1, 14.75 - i * 0.2, 14.75 - i * 0.2 + 1.65), zorder=3 + i, aspect="auto")
        ax.add_patch(Rectangle((22.9 + i * 0.3, 14.75 - i * 0.2), 1.1, 1.65, fc="none", ec="#595959", lw=0.5, zorder=3 + i))
    ax.text(23.9, 13.75, "panel crops", ha="center", va="center", fontsize=6.6, style="italic")
    rows = [("Judge ensemble", ["VLM ×4", "ConvNeXt", "palette-DG"], 16.75),
            ("Thermal / external", ["ΔT (dt)", "PV-HSD", "HSA"], 15.35),
            ("Overlay marker", ["Rule", "Marker CNN", "Self-train"], 13.95)]
    for r_, (lab, chips, y) in enumerate(rows):
        path(ax, [(25.15, 15.15), (25.55, 15.15), (25.55, y + 0.35), (26.0, y + 0.35)], lw=0.9)
        ax.text(26.05, y + 0.92, lab, ha="left", va="center", fontsize=6.6, style="italic", color="#595959")
        for c_, t in enumerate(chips):
            rbox(ax, 26.0 + c_ * 2.2, y, 2.05, 0.7, "white", t, fs=6.6, r=0.15)
            ax.patches[-1].set_facecolor(PASTEL[(r_ * 3 + c_) % len(PASTEL)]); ax.patches[-1].set_edgecolor("#8C8C8C"); ax.patches[-1].set_linewidth(0.6)
        path(ax, [(32.6, y + 0.35), (33.2, y + 0.35), (33.2, 15.7), (33.6, 15.7)] if r_ != 1 else [(32.6, y + 0.35), (33.6, y + 0.35)], lw=0.9, head=(r_ == 1))
    op(ax, 34.0, 15.7, "+", r=0.4, fs=11)
    path(ax, [(34.4, 15.7), (34.95, 15.7)])
    rbox(ax, 34.9, 14.1, 1.3, 3.2, "purple", "PU / LLP Ranking", fs=6.6, rot=90)
    path(ax, [(36.15, 15.7), (36.7, 15.7)])
    rbox(ax, 36.7, 14.1, 2.6, 3.2, "white", "candidate\nhotspots\n(ranked)", fs=7.3)
    # ---------------- 右中：DLLP-CNN ----------------
    panel(ax, 22.4, 6.85, 17.3, 6.0, "Deep Learning from Label Proportions (DLLP-CNN)")
    for i, c in enumerate(crops[2:6]):
        ax.imshow(c, extent=(23.0 + i * 0.32, 23.0 + i * 0.32 + 1.15, 8.6 - i * 0.22, 8.6 - i * 0.22 + 1.75), zorder=3 + i, aspect="auto")
        ax.add_patch(Rectangle((23.0 + i * 0.32, 8.6 - i * 0.22), 1.15, 1.75, fc="none", ec="#595959", lw=0.5, zorder=3 + i))
    ax.text(24.0, 7.55, "bag $B$, $|B|=k$", ha="center", va="center", fontsize=7.2)
    path(ax, [(25.3, 9.45), (26.15, 9.45)])
    ax.add_patch(Polygon([[26.2, 11.2], [28.9, 10.35], [28.9, 8.55], [26.2, 7.7]], closed=True, fc=BLUE_F, ec=BLUE_E, lw=1.1, zorder=3))
    ax.text(27.55, 9.45, "ResNet-18", ha="center", va="center", fontsize=8.0, zorder=4)
    path(ax, [(28.9, 9.45), (29.65, 9.45)])
    for i in range(6):
        ax.add_patch(Rectangle((29.65, 8.0 + i * 0.48), 0.75, 0.48, fc=PASTEL[i], ec="#8C8C8C", lw=0.5, zorder=3))
    ax.text(30.02, 11.2, "$p_i$", ha="center", va="center", fontsize=9)
    path(ax, [(30.4, 9.45), (31.25, 9.45)])
    op(ax, 31.7, 9.45, "μ", fs=9.5)
    ax.text(31.7, 8.55, "$\\bar{p}_B$", ha="center", va="center", fontsize=9)
    path(ax, [(32.12, 9.45), (33.0, 9.45)])
    rbox(ax, 33.0, 8.35, 6.25, 2.2, "green", "", lw=1.0)
    ax.text(36.12, 10.02, "Proportion Loss", ha="center", va="center", fontsize=7.8)
    ax.text(36.12, 9.15, "$L=\\mathrm{BCE}(\\bar{p}_B,\\, r_B)\\cdot\\sqrt{|B|}$", ha="center", va="center", fontsize=8.6)
    ax.text(26.2, 7.25, "consensus of 4 model versions → selection", ha="left", va="center", fontsize=6.8, style="italic", color="#595959")
    # ---------------- 右下：排行榜分組檢測 ----------------
    panel(ax, 22.4, 0.35, 17.3, 6.2, "Leaderboard Group Testing")
    ax.text(23.0, 5.25, "CNN rank", ha="left", va="center", fontsize=7.0, style="italic", color="#595959")
    bx, bw = 24.9, 0.19                         # 1 名 = 0.19 單位
    segs = [(1, 10, "#9BCB7E", "≈94%"), (11, 40, "#E8A0A0", "≈15%"), (41, 60, "#9BCB7E", "≈55%")]
    for name, n, yy in [("10:10", 10, 4.45), ("40:20", 40, 3.65), ("60:30", 60, 2.85)]:
        ax.text(24.75, yy + 0.25, name, ha="right", va="center", fontsize=7.2)
        for a, b, col, _ in segs:
            if a > n:
                continue
            ax.add_patch(Rectangle((bx + (a - 1) * bw, yy), (min(b, n) - a + 1) * bw, 0.5, fc=col, ec="white", lw=0.6, zorder=3))
    for a, b, col, t in segs:
        ax.text(bx + ((a + b) / 2 - 0.5) * bw, 2.35, t, ha="center", va="center", fontsize=6.9)
    ax.text(bx + 30 * bw, 1.75, "true-hotspot rate per segment (add side)", ha="center", va="center", fontsize=6.7, style="italic", color="#595959")
    path(ax, [(36.6, 3.9), (37.15, 3.9)], lw=0.9)
    op(ax, 36.2, 3.9, "S", r=0.38, fs=8)
    path(ax, [(bx + 60 * bw + 0.15, 3.9), (35.82, 3.9)], lw=0.9)
    op(ax, 37.55, 3.9, "D", r=0.38, fs=8)
    path(ax, [(37.93, 3.9), (38.35, 3.9), (38.35, 5.35)], lw=0.9)
    rbox(ax, 37.7, 5.35, 1.3, 0.75, "white", "$r_B$", fs=9)
    op(ax, 23.35, 0.95, "S", r=0.3, fs=6.8); ax.text(23.8, 0.95, "Submit nested file", ha="left", va="center", fontsize=7.0)
    op(ax, 28.6, 0.95, "D", r=0.3, fs=6.8); ax.text(29.05, 0.95, "Difference  Δhotspot → $r=(\\Delta h+0.0003k)/0.00085k$", ha="left", va="center", fontsize=7.0)
    # r_B → DLLP 損失（粗藍線，類似參考圖的 proposal features）
    ax.plot([38.35, 38.35, 39.45, 39.45], [6.1, 6.55, 6.55, 9.45], color=DEEP, lw=1.6, zorder=2)
    ax.annotate("", xy=(39.25, 9.45), xytext=(39.45, 9.45), arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=DEEP, lw=1.6))
    # DLLP → 候選排序（往上）
    ax.plot([30.02, 30.02], [11.5, 11.95], color=DEEP, lw=1.6, zorder=2)
    ax.annotate("", xy=(37.85, 14.25), xytext=(37.85, 11.95), arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=DEEP, lw=1.6))
    ax.plot([30.02, 37.85], [11.95, 11.95], color=DEEP, lw=1.6, zorder=2)
    # ---------------- 放大連線（虛線） ----------------
    for (px, py) in [(22.4, 18.75), (22.4, 13.15)]:
        ax.plot([20.6, px], [8.2, py], color="#9A9A9A", lw=0.7, ls=(0, (4, 3)), zorder=0.8)
    for (px, py) in [(22.4, 12.85), (22.4, 6.85)]:
        ax.plot([20.6, px], [7.6, py], color="#9A9A9A", lw=0.7, ls=(0, (4, 3)), zorder=0.8)
    for (px, py) in [(22.4, 6.55), (22.4, 0.35)]:
        ax.plot([20.6, px], [6.95, py], color="#9A9A9A", lw=0.7, ls=(0, (4, 3)), zorder=0.8)
    fig.savefig(os.path.join(OUT, "fig_architecture.png"), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(OUT, "fig_architecture.pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.03)
    print("→ report/fig_architecture.png / .pdf")


if __name__ == "__main__":
    main()
