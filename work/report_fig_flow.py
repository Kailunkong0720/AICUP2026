# -*- coding: utf-8 -*-
"""正式報告必附圖（12/10）：fig1 推論系統架構（每個方塊標模型 / 演算法、每個箭頭標資料）、fig2 訓練流程。
版面依報告內文寬度 5.84 吋（A4，左 3.17 / 右 3.0 cm）以原尺寸繪製；中文標楷體、英數 Times New Roman。
輸出 report/fig1_inference.{png,pdf}、report/fig2_training.{png,pdf}
用法：python work/report_fig_flow.py
"""
import os
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(ROOT, "report")
for f in ("times.ttf", "timesbd.ttf", "timesi.ttf", "kaiu.ttf"):
    font_manager.fontManager.addfont(os.path.join(r"C:\Windows\Fonts", f))
plt.rcParams.update({"font.family": ["Times New Roman", "DFKai-SB"], "font.size": 7.6, "mathtext.fontset": "stix", "pdf.fonttype": 42})
INK = "#111111"
K = {"data": ("#FFFFFF", "#444444"), "pre": ("#F2F2F2", "#8A8A8A"), "model": ("#DCE9F5", "#3F78B5"), "core": ("#B9DCE8", "#1E6F8A"),
     "rule": ("#F2F2F2", "#8A8A8A"), "text": ("#FCE9DA", "#CC8A4E"), "out": ("#E4F1DC", "#5DA046"), "lb": ("#EFE6F6", "#8358A8")}


def canvas(w, h):
    fig = plt.figure(figsize=(w / 10, h / 10)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); return fig, ax


def box(ax, x, y, w, h, t, kind="model", fs=7.4, title=None, lw=0.8, ls="-", z=3):
    fc, ec = K[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.7", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if title:
        ax.text(x + w / 2, y + h - 1.35, title, ha="center", va="center", fontsize=fs + 0.5, fontweight="bold", zorder=z + 1, color=INK)
        ax.text(x + w / 2, y + (h - 2.0) / 2 + 0.1, t, ha="center", va="center", fontsize=fs, zorder=z + 1, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, zorder=z + 1, linespacing=1.35)


def ar(ax, pts, lab=None, at=None, color="#333333", ls="-", lw=0.8, ha="left", head=True, fs=6.6):
    xs, ys = zip(*pts); ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=2, solid_joinstyle="miter")
    if head:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]; n = np.hypot(x1 - x0, y1 - y0); u = ((x1 - x0) / n, (y1 - y0) / n); a, b = 1.05, 0.42; c = (x1 - u[0] * a, y1 - u[1] * a)
        ax.add_patch(Polygon([(x1, y1), (c[0] - u[1] * b, c[1] + u[0] * b), (c[0] + u[1] * b, c[1] - u[0] * b)], closed=True, fc=color, ec=color, lw=0.2, zorder=2.1))
    if lab:
        ax.text(at[0], at[1], lab, ha=ha, va="center", fontsize=fs, color="#7A2E12", zorder=6, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))


def sec(ax, y0, y1, t, w):
    ax.add_patch(Rectangle((0.2, y0), w - 0.4, y1 - y0, fc="#FAFAFA", ec="#CFCFCF", lw=0.5, ls=(0, (3, 2)), zorder=0.5))
    ax.text(1.55, (y0 + y1) / 2, t, ha="center", va="center", rotation=90, fontsize=7.6, fontweight="bold", color="#444444")


def thumb(ax, m, f, x, y, w, h):
    a = cv2.cvtColor(cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", "test", m, "image", f), np.uint8), 1), cv2.COLOR_BGR2RGB)
    for q in (2, 1):
        ax.add_patch(Rectangle((x + q * .45, y + q * .45), w, h, fc="white", ec="#777777", lw=0.5, zorder=2))
    ax.imshow(a, extent=(x, x + w, y, y + h), aspect="auto", zorder=3); ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#333333", lw=0.5, zorder=3.1))


def save(fig, n):
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, n + "." + e), dpi=400, facecolor="white")
    plt.close(fig)


def fig1():
    W, H = 58.4, 88.0; fig, ax = canvas(W, H); L = 3.2
    sec(ax, 78.2, 87.6, "輸　入", W); sec(ax, 69.6, 76.2, "前處理", W); sec(ax, 57.6, 67.6, "瑕疵定位", W); sec(ax, 49.4, 55.4, "後處理", W)
    sec(ax, 40.0, 47.2, "外框精修", W); sec(ax, 18.6, 37.8, "類別判斷", W); sec(ax, 9.0, 16.6, "根因文字", W); sec(ax, 1.0, 6.6, "輸　出", W)
    # 輸入
    thumb(ax, "EO", "test_080.jpg", 9.4, 80.6, 10.4, 5.85); thumb(ax, "IR", "test_003.jpg", 33.6, 80.6, 7.3, 5.85); thumb(ax, "IR", "test_280.jpg", 44.4, 80.6, 7.3, 5.85)
    ax.text(14.6, 79.45, "EO 可見光 1920×1080（696 張）", ha="center", va="center", fontsize=7); ax.text(43.0, 79.45, "IR 熱影像 640×512（灰階 496、偽彩色 200 張）", ha="center", va="center", fontsize=7)
    ar(ax, [(21.6, 83.4), (32.6, 83.4)], ls=(0, (3, 2)), color="#8358A8", head=False); ax.text(27.1, 84.6, "同檔名配對", ha="center", fontsize=6.6, color="#8358A8"); ax.text(27.1, 82.2, "不做像素對位", ha="center", va="center", fontsize=6.6, color="#8358A8")
    # 前處理
    box(ax, L, 70.3, 24.0, 5.2, "等比縮放至長邊 1280 或 1920、補邊、\n像素值除以 255", "pre"); box(ax, 30.0, 70.3, 27.6, 5.2, "判斷是否偽彩色 → 以色盤反查轉為灰階；\n等比縮放至長邊 640、除以 255", "pre")
    ar(ax, [(14.6, 78.6), (14.6, 75.5)], "EO 影像（BGR）", (15.3, 77.2)); ar(ax, [(43.0, 78.6), (43.0, 75.5)], "IR 影像（BGR）", (43.7, 77.2))
    # 瑕疵定位
    for x, w, t, a in [(L, 7.6, "面板分割\nYOLO11l-seg\n輸入 1920", 7.0), (11.4, 7.6, "裂紋分割\nYOLO11m-seg\n輸入 1280", 15.2), (19.6, 7.6, "面板旋轉框\nYOLO11m-OBB\n輸入 1280", 23.4),
                       (30.0, 12.8, "面板分割\nYOLO11m-seg\n輸入 640", 36.4), (44.8, 12.8, "面板旋轉框（斜拍近拍）\nYOLO11m-OBB\n輸入 640", 51.2)]:
        box(ax, x, 58.6, w, 7.6, t, "model", fs=7.0); ar(ax, [(a, 70.3), (a, 66.2)]); ar(ax, [(a, 58.6), (a, 54.6)])
    ax.text(15.2, 68.6, "正規化 EO 影像", ha="center", va="center", fontsize=6.6, color="#7A2E12", bbox=dict(fc="white", ec="none", pad=0.6), zorder=6); ax.text(43.8, 68.6, "正規化灰階影像", ha="center", va="center", fontsize=6.6, color="#7A2E12", bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
    ax.text(15.2, 56.5, "多邊形／旋轉框、類別、信心值", ha="center", va="center", fontsize=6.6, color="#7A2E12", bbox=dict(fc="white", ec="none", pad=0.6), zorder=6); ax.text(43.8, 56.5, "多邊形／旋轉框、信心值", ha="center", va="center", fontsize=6.6, color="#7A2E12", bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
    box(ax, L, 50.2, 54.4, 4.4, "NMS（IoU 0.6）→ 信心門檻（面板 0.65、裂紋 0.50）→ 前景裁切 → 結構規則（合併、拆分、補格、去重）\n→ EO 兩條偵測鏈依框面積離散度逐張擇一", "rule", fs=7.2)
    # 外框精修
    box(ax, L, 40.9, 26.0, 5.4, "四角點回歸（EO、灰階 IR）\nConvNeXt-Tiny 熱圖 ×3 尺寸，四角取平均", "model", fs=7.2); box(ax, 31.6, 40.9, 26.0, 5.4, "彩色外框模型（偽彩色 IR）\n同架構 ×3 尺寸＋4 視角 TTA＋分類別校準", "model", fs=7.2)
    ar(ax, [(16.2, 50.2), (16.2, 46.3)], "候選外框、影像", (16.9, 48.3)); ar(ax, [(44.6, 50.2), (44.6, 46.3)], "候選外框、影像", (45.3, 48.3))
    # 類別判斷
    box(ax, L, 27.2, 10.2, 8.6, "沿用\nYOLO11m-seg\n的裂紋類別", "model", title="裂紋", fs=7.0); box(ax, 14.8, 27.2, 13.6, 8.6, "ConvNeXt ×8\n機率平均\n依名次取片", "model", title="灰階 hotspot", fs=7.0)
    ar(ax, [(8.3, 40.9), (8.3, 35.8)], "EO 四點外框", (3.5, 38.95)); ar(ax, [(21.6, 40.9), (21.6, 35.8)], "面板切圖 64×96", (16.6, 38.95))
    ax.add_patch(FancyBboxPatch((30.0, 19.4), 27.6, 16.9, boxstyle="round,pad=0,rounding_size=0.8", fc="#EEF5FA", ec="#3F78B5", lw=0.9, zorder=2.5)); ax.text(43.8, 35.1, "偽彩色 hotspot", ha="center", va="center", fontsize=7.9, fontweight="bold", zorder=4)
    sub = [(31.0, 28.0, "VLM ×4（零樣本）\nConvNeXt、palette-DG", "model"), (44.6, 28.0, "相對溫差 ΔT\nPV-HSD YOLO11m、HSA", "model"), (44.6, 20.6, "方框 CNN\nPU／監督式／LLP", "model"), (31.0, 20.6, "DLLP-CNN（ResNet-18）\n四版共識", "core")]
    for x, y, t, k in sub:
        box(ax, x, y, 11.6 if x < 40 else 12.2, 5.4, t, k, fs=6.7, z=4)
    ar2 = lambda p, t, at, ha="center": (ax.plot(*zip(*p), color="#333333", lw=0.8, zorder=4.5), ax.add_patch(Polygon(tri(p), closed=True, fc="#333333", ec="none", zorder=4.6)), ax.text(*at, t, ha=ha, va="center", fontsize=6.0, color="#7A2E12", zorder=6))
    def tri(p):
        (x0, y0), (x1, y1) = p[-2], p[-1]; n = np.hypot(x1 - x0, y1 - y0); u = ((x1 - x0) / n, (y1 - y0) / n); c = (x1 - u[0] * .8, y1 - u[1] * .8); return [(x1, y1), (c[0] - u[1] * .38, c[1] + u[0] * .38), (c[0] + u[1] * .38, c[1] - u[0] * .38)]
    ar2([(42.6, 30.7), (44.6, 30.7)], "分數", (43.6, 32.3)); ar2([(50.7, 28.0), (50.7, 26.0)], "候選面板", (53.3, 27.0)); ar2([(44.6, 23.3), (42.6, 23.3)], "選片", (43.6, 24.9))
    ar(ax, [(44.6, 40.9), (44.6, 36.3)], "面板切圖 64×96、96×64", (45.3, 38.95))
    box(ax, L, 19.6, 25.2, 4.4, "排行榜回饋：各批次的真比例（離線取得）\n用於訓練 DLLP-CNN 與決定選片區段", "lb", fs=6.8, ls=(0, (3, 2))); ar(ax, [(28.4, 21.8), (31.0, 21.8)], ls=(0, (3, 2)), color="#8358A8")
    # 根因文字
    box(ax, L, 9.8, 54.4, 5.9, "成因判斷：同檔名 EO 是否偵測到裂紋（EO／IR 於決策層融合）、電池串亮帶特徵、裂紋區平均亮度\n→ 對應到該成因的參考描述（共 5 句）", "text", fs=7.3)
    ar(ax, [(5.2, 27.2), (5.2, 25.5), (2.65, 25.5), (2.65, 17.6), (5.2, 17.6), (5.2, 15.7)])
    ar(ax, [(21.6, 27.2), (21.6, 25.2), (29.2, 25.2), (29.2, 15.7)]); ar(ax, [(43.8, 19.4), (43.8, 15.7)])
    ax.text(6.0, 17.1, "裂紋框與影像", ha="left", va="center", fontsize=6.6, color="#7A2E12", bbox=dict(fc="white", ec="none", pad=0.6), zorder=6); ax.text(22.6, 17.6, "hotspot 框與影像", ha="left", va="center", fontsize=6.6, color="#7A2E12", bbox=dict(fc="white", ec="none", pad=0.6), zorder=6); ax.text(44.5, 17.6, "hotspot 框", ha="left", va="center", fontsize=6.6, color="#7A2E12", bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
    box(ax, 12.0, 1.8, 36.8, 4.0, "提交檔 submission.json（1,392 張影像）", "out", fs=7.8); ar(ax, [(30.4, 9.8), (30.4, 5.8)], "類別、四點外框、根因文字", (31.1, 7.8))
    save(fig, "fig1_inference")


def fig2():
    W, H = 58.4, 80.0; fig, ax = canvas(W, H)
    cols = [(1.0, 15.6), (21.4, 17.6), (43.8, 13.6)]
    for (x, w), t in zip(cols, ("資料", "訓練", "產出權重")):
        ax.text(x + w / 2, 78.6, t, ha="center", va="center", fontsize=8.6, fontweight="bold")
    def row(y, h, d, m, o, l1, l2, dk="data", mk="model"):
        box(ax, cols[0][0], y, cols[0][1], h, d, dk, fs=6.9); box(ax, cols[1][0], y, cols[1][1], h, m, mk, fs=6.9); box(ax, cols[2][0], y, cols[2][1], h, o, "out", fs=6.9); c = y + h / 2
        ar(ax, [(cols[0][0] + cols[0][1], c), (cols[1][0], c)], l1, (cols[0][0] + cols[0][1] + 2.4, c + 1.35), ha="center", fs=6.2); ar(ax, [(cols[1][0] + cols[1][1], c), (cols[2][0], c)], l2, (cols[1][0] + cols[1][1] + 2.4, c + 1.35), ha="center", fs=6.2)
    row(69.6, 7.2, "主辦單位訓練集\nEO、IR 各 1,046 張\n面板、裂紋外框", "YOLO11 微調（COCO 權重）\nseg 與 OBB，EO／IR 分開", "EO：l-seg、m-seg、m-OBB\nIR：m-seg、m-OBB", "影像、外框", "權重")
    row(59.4, 7.2, "訓練集四點外框\n（排除 104 張留出影像）", "四角點回歸 第 1 階段\nConvNeXt-Tiny、L1 損失", "老師模型\n128／192／256", "切圖、四角", "權重")
    row(49.2, 7.2, "訓練集外框\n＋測試影像偽外框\n＋留出影像偽外框", "四角點回歸 第 2 階段\n自我訓練，30 輪", "學生模型（最終使用）\nEO、灰階 IR、彩色", "切圖、偽標籤", "權重")
    ar(ax, [(50.6, 59.4), (50.6, 57.9), (8.8, 57.9), (8.8, 56.4)], "老師模型的預測外框（偽標籤）", (29.7, 57.9), ha="center", ls=(0, (3, 2)), fs=6.4)
    row(39.0, 7.2, "訓練集 IR 面板切圖\n灰階、測試色盤上色", "ConvNeXt 分類器（BCE）\npalette-DG（加一致性損失）\n成對排序微調 1 輪", "灰階 8 個\npalette-DG 6 個\n成對排序 3 個", "切圖、標籤", "權重")
    row(29.6, 6.4, "PV-HSD-2025\nRoboflow、ThermoSolar-PV", "YOLO11 熱斑偵測\nConvNeXt 面板分類", "熱斑偵測器 5 個\n面板分類器 6 個", "影像、熱斑框", "權重", dk="pre")
    row(20.2, 6.4, "偽彩色測試影像\n（無標註）", "規則偵測 → 方框 CNN 第 1 輪\n→ 第 2 輪自我訓練", "方框 CNN 2 個", "偽標籤", "權重")
    row(8.2, 8.6, "排行榜分數差反推的\n各批次真比例\n＋方框面板、已知面板", "PU → 監督式 → LLP → 校準 MLP\nDLLP-CNN 第 1 版\n→ 第 2 版、第 3 版", "HistGB、MLP\nDLLP-CNN 5／5／6 個\n亂數種子", "面板特徵\n或切圖", "權重、分數", dk="lb", mk="core")
    ar(ax, [(50.6, 8.2), (50.6, 4.6), (8.8, 4.6), (8.8, 8.2)], "新一批選片 → 上傳 → 分數差", (29.7, 4.6), ha="center", ls=(0, (3, 2)), color="#8358A8", fs=6.4)
    for x, k, t in [(3.0, "data", "主辦資料"), (14.0, "pre", "外部資料"), (25.0, "lb", "排行榜回饋"), (37.0, "model", "訓練"), (46.0, "out", "權重")]:
        fc, ec = K[k]; ax.add_patch(Rectangle((x, 0.9), 1.8, 1.4, fc=fc, ec=ec, lw=0.7)); ax.text(x + 2.4, 1.6, t, ha="left", va="center", fontsize=6.8)
    save(fig, "fig2_training")


if __name__ == "__main__":
    fig1(); fig2(); print("→ report/fig1_inference、fig2_training")
