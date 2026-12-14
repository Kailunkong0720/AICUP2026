# -*- coding: utf-8 -*-
"""報告案例圖（12/10）：讀 report/eval_val.json（report_eval.py 的留出預測），畫成功 / 失敗各 3 例：原始影像、標準答案、系統預測（框 + 根因文字）。
輸出 report/fig4_success.png、report/fig5_failure.png
用法：python work/report_cases.py"""
import json, os, sys, textwrap
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); OUT = os.path.join(ROOT, "report")
import official_metric as M
for f in ("times.ttf", "kaiu.ttf"): font_manager.fontManager.addfont(os.path.join(r"C:\Windows\Fonts", f))
plt.rcParams.update({"font.family": ["Times New Roman", "DFKai-SB"], "font.size": 7.6})
P = json.load(open(os.path.join(OUT, "eval_val.json"), encoding="utf-8"))["pred"]
C = {"solar_panel": "#29B6F6", "hotspot": "#FF1744", "crack": "#FFC400"}
OK = [("(a)", "EO", "train_0065"), ("(b)", "EO", "train_0199"), ("(c)", "IR", "train_0095")]
NG = [("(a)", "IR", "train_0244"), ("(b)", "IR", "train_0937"), ("(c)", "EO", "train_0271")]


def wrap(t, n):
    L = [t[i:i + n] for i in range(0, len(t), n)]
    if len(L) > 1 and len(L[-1]) <= 3: L = [t[:len(t) // 2 + 1], t[len(t) // 2 + 1:]]          # 避免最後一行只剩一兩個字
    if len(L) > 1 and L[1][0] in "，。、；": L = [L[0] + L[1][0], L[1][1:]]
    return "\n".join(L)


def draw(cases, name):
    Hs = [(1080 / 1920 if m == "EO" else 512 / 640) for _, m, _ in cases]; w = 1.92; gap = 0.035; tx_h = 0.50; top = 0.24; bot = 0.24      # 吋
    FH = top + sum(w * h + tx_h for h in Hs) + bot; fig = plt.figure(figsize=(5.84, FH)); ax = np.empty((3, 3), object); y = FH - top
    for r, h in enumerate(Hs):
        y -= w * h
        for c in range(3): ax[r, c] = fig.add_axes([(0.005 + c * (w + gap)) / 5.84, y / FH, w / 5.84, w * h / FH])
        y -= tx_h
    for c, t in enumerate(("原始影像", "標準答案", "系統預測")): ax[0, c].set_title(t, fontsize=8.6, pad=4)
    for r, (lab, m, i) in enumerate(cases):
        k = "train/%s/image/%s.jpg" % (m, i); img = cv2.cvtColor(cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_16_train_set", *k.split("/")), np.uint8), 1), cv2.COLOR_BGR2RGB)
        gt = M.load_train_gt([i])[k]; pr = P[k]; H, W = img.shape[:2]
        for c, objs in enumerate((None, gt, pr)):
            a = ax[r, c]; a.imshow(img); a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, W); a.set_ylim(H, 0)
            for s in a.spines.values(): s.set_linewidth(0.5)
            for o in objs or []:
                ab = o["label"] != "solar_panel"; a.add_patch(Polygon(M.to_poly(o["points"]).exterior.coords[:-1], closed=True, fill=False, ec=C[o["label"]], lw=1.6 if ab else 0.5, zorder=3 if ab else 2))
        tx = lambda objs: [o for o in objs if o["label"] != "solar_panel"]
        ax[r, 0].set_xlabel("%s %s（%s）" % (lab, i, m), fontsize=7.4, labelpad=3)
        g = tx(gt); q = tx(pr)
        ax[r, 1].set_xlabel("%s ×%d\n%s" % (g[0]["label"], len(g), wrap(g[0]["reason"], 17)), fontsize=6.8, labelpad=3, linespacing=1.25)
        if q: t = "%s ×%d\n%s" % (q[0]["label"], len(q), wrap(q[0]["reason"], 17))
        else:
            best = max(o.get("score", 0) for o in pr); t = "未輸出 hotspot\n最高機率 %.4f，低於門檻 0.5" % best
        ax[r, 2].set_xlabel(t, fontsize=6.8, labelpad=3, linespacing=1.25)
    for x, (l, t) in zip((0.2, 0.45, 0.68), (("solar_panel", "solar_panel"), ("hotspot", "hotspot"), ("crack", "crack"))):
        fig.add_artist(plt.Line2D([x, x + 0.035], [0.09 / FH, 0.09 / FH], color=C[l], lw=1.8)); fig.text(x + 0.045, 0.09 / FH, t, va="center", fontsize=7.6)
    fig.savefig(os.path.join(OUT, name), dpi=400, facecolor="white"); plt.close(fig)


draw(OK, "fig4_success.png"); draw(NG, "fig5_failure.png"); print("ok")
