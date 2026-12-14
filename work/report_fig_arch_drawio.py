# -*- coding: utf-8 -*-
"""報告架構圖的 draw.io 版（12/9 fork）：與 work/report_fig_arch.py 同一張圖、同一組座標，輸出可編輯的 report/fig_architecture.drawio。
- 方框、文字、箭頭全部是 draw.io 原生物件（箭頭連到方框，移動方框時箭頭跟著走）；數學符號用 HTML（斜體 Times New Roman、上下標）。
- 影像（測試圖縮圖、面板裁切）以 data URI 內嵌，檔案可單獨開啟，不需外部圖檔。
- 座標：report_fig_arch.py 的 40 × 19 單位畫布，1 單位 = 40 px（y 軸翻轉）；字級 1 pt = 40/18 px。
用法：python work/report_fig_arch_drawio.py   （在 app.diagrams.net 或 draw.io 桌面版開啟輸出檔）
"""
import base64, os, sys
from xml.sax.saxutils import quoteattr

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(ROOT, "report")
sys.path.insert(0, HERE)
import report_fig_arch as A  # noqa: E402  （共用影像讀取與面板裁切）

S, H = 40.0, 19.0                     # 1 單位 = 40 px；畫布高 19 單位
PT = S / 18.0                          # 1 pt（matplotlib 字級）= 2.22 px
LW = 1.8                               # 1 pt 線寬 → 1.8 px
FONT = "Arial"
MATH = "Times New Roman"
cells = []
_n = [0]


def nid(prefix="c"):
    _n[0] += 1
    return "%s%d" % (prefix, _n[0])


def R(x, y, w, h):
    """matplotlib 左下角座標 → draw.io 左上角 px"""
    return x * S, (H - (y + h)) * S, w * S, h * S


def P(x, y):
    return x * S, (H - y) * S


def style(**kw):
    return "".join("%s=%s;" % (k, v) for k, v in kw.items())


def vertex(x, y, w, h, st, value="", cid=None):
    cid = cid or nid()
    X, Y, Wd, Ht = R(x, y, w, h)
    cells.append('<mxCell id="%s" value=%s style=%s vertex="1" parent="1"><mxGeometry x="%.1f" y="%.1f" width="%.1f" height="%.1f" as="geometry"/></mxCell>'
                 % (cid, quoteattr(value), quoteattr(st), X, Y, Wd, Ht))
    return cid


def box(x, y, w, h, fill, stroke, text="", fs=8.2, r=0.28, lw=1.0, dashed=None, italic=False, color="#262626", vertical=False, extra=None):
    st = dict(rounded=1, whiteSpace="wrap", html=1, absoluteArcSize=1, arcSize="%.1f" % (2 * r * S), fillColor=fill, strokeColor=stroke,
              strokeWidth="%.1f" % (lw * LW), fontFamily=FONT, fontSize="%.1f" % (fs * PT), fontColor=color)
    if dashed:
        st.update(dashed=1, dashPattern=dashed)
    if italic:
        st["fontStyle"] = 2
    if vertical:
        st["horizontal"] = 0
    st.update(extra or {})
    return vertex(x, y, w, h, style(**st), text)


def text(cx, cy, s, fs=8, ha="center", va="center", italic=False, color="#262626", w=None, h=None, family=FONT):
    w = w if w is not None else max(2.0, 0.07 * fs * max(len(l) for l in s.replace("<br>", "\n").split("\n")) * 0.62 + 0.4)
    h = h if h is not None else 0.06 * fs * (s.count("<br>") + 1) + 0.15
    x = cx - w / 2 if ha == "center" else (cx if ha == "left" else cx - w)
    y = cy - h / 2 if va == "center" else (cy - h if va == "top" else cy)
    st = dict(text=None, html=1, whiteSpace="wrap", strokeColor="none", fillColor="none", fontFamily=family, fontSize="%.1f" % (fs * PT),
              fontColor=color, align=ha, verticalAlign={"center": "middle", "top": "top", "bottom": "bottom"}[va], spacing=0)
    if italic:
        st["fontStyle"] = 2
    return vertex(x, y, w, h, "".join(k + ";" if v is None else "%s=%s;" % (k, v) for k, v in st.items()), s)


def circle(cx, cy, r, s, fs=9):
    return vertex(cx - r, cy - r, 2 * r, 2 * r,
                  style(ellipse=None, whiteSpace="wrap", html=1, aspect="fixed", fillColor="#FFFFFF", strokeColor="#262626", strokeWidth="%.1f" % LW,
                        fontFamily=FONT, fontSize="%.1f" % (fs * PT), fontColor="#262626").replace("ellipse=None;", "ellipse;"), s)


def rect(x, y, w, h, fill, stroke, lw=0.6):
    return vertex(x, y, w, h, style(rounded=0, html=1, fillColor=fill, strokeColor=stroke, strokeWidth="%.1f" % (lw * LW)))


def image(x, y, w, h, rgb, border="#595959", lw=0.6, scale=2.0, jpeg=True):
    """影像以 data URI 內嵌（draw.io 慣例：data:image/jpeg,<base64>，不寫 ;base64）。"""
    Wd, Ht = int(round(w * S * scale)), int(round(h * S * scale))
    im = rgb if rgb.shape[1] <= Wd else cv2.resize(rgb, (Wd, Ht), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg" if jpeg else ".png", cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 88] if jpeg else [])
    uri = "data:image/%s,%s" % ("jpeg" if jpeg else "png", base64.b64encode(buf.tobytes()).decode())
    return vertex(x, y, w, h, style(shape="image", html=1, imageAspect=0, aspect="fixed", image=uri, imageBorder=border,
                                    strokeWidth="%.1f" % (lw * LW)))


def card(rgb, x, y, w, h, n=2, d=0.22):
    for k in range(n, 0, -1):
        rect(x + k * d, y - k * d, w, h, "#FFFFFF", "#8C8C8C")
    return image(x, y, w, h, rgb)


def edge(src=None, tgt=None, pts=(), sp=None, tp=None, exit=None, entry=None, head=True, color="#7F7F7F", lw=1.0, dashed=None):
    st = dict(edgeStyle="none", html=1, rounded=0, endArrow="block" if head else "none", endFill=1, endSize=6, startArrow="none",
              strokeColor=color, strokeWidth="%.1f" % (lw * LW))
    if exit:
        st.update(exitX=exit[0], exitY=exit[1], exitDx=0, exitDy=0)
    if entry:
        st.update(entryX=entry[0], entryY=entry[1], entryDx=0, entryDy=0)
    if dashed:
        st.update(dashed=1, dashPattern=dashed)
    g = []
    if sp:
        g.append('<mxPoint x="%.1f" y="%.1f" as="sourcePoint"/>' % P(*sp))
    if tp:
        g.append('<mxPoint x="%.1f" y="%.1f" as="targetPoint"/>' % P(*tp))
    if pts:
        g.append('<Array as="points">%s</Array>' % "".join('<mxPoint x="%.1f" y="%.1f"/>' % P(*p) for p in pts))
    attrs = (' source="%s"' % src if src else "") + (' target="%s"' % tgt if tgt else "")
    cells.append('<mxCell id="%s" style=%s edge="1" parent="1"%s><mxGeometry relative="1" as="geometry">%s</mxGeometry></mxCell>'
                 % (nid("e"), quoteattr(style(**st)), attrs, "".join(g)))


def m(s):
    """HTML 數學斜體"""
    return '<i style="font-family:%s">%s</i>' % (MATH, s)


BLUE, GRAY, PURP, GRN, WHITE = ("#DAE8F6", "#5B9BD5"), ("#E7E6E6", "#A5A5A5"), ("#E9DDF3", "#B48FD0"), ("#DDEFD5", "#8CC26B"), ("#FFFFFF", "#A5A5A5")
DEEP, PASTEL = "#3A6EA5", A.PASTEL


def main():
    crops = A.panel_crops()
    # ---------------- 最底層：放大虛線、中間灰底 ----------------
    for (a, b) in [((20.6, 8.2), (22.4, 18.75)), ((20.6, 8.2), (22.4, 13.15)), ((20.6, 7.6), (22.4, 12.85)), ((20.6, 7.6), (22.4, 6.85)),
                   ((20.6, 6.95), (22.4, 6.55)), ((20.6, 6.95), (22.4, 0.35))]:
        edge(sp=a, tp=b, head=False, color="#9A9A9A", lw=0.7, dashed="4 3")
    box(10.6, 9.35, 10.4, 8.85, "#F2F2F2", "none", r=0.5)
    # ---------------- 左：輸入與面板分割 ----------------
    text(5.0, 18.25, "Panel Segmentation<br>(YOLO11-seg / OBB)", fs=8.6, w=6.5)
    seg = box(1.9, 13.3, 6.2, 3.6, *BLUE, r=0.45, lw=1.1, dashed="3 2")
    for i, hh in enumerate([2.9, 2.35, 1.8, 1.25]):
        box(2.45 + i * 1.42, 15.1 - hh / 2, 1.0, hh, "#5B9BD5", "none", r=0.12)
    eo = card(A.IMG("EO", "test_080.jpg"), 2.3, 8.55, 4.6, 2.6)
    card(A.IMG("IR", "test_003.jpg"), 0.55, 4.55, 3.5, 2.8)
    card(A.IMG("IR", "test_280.jpg"), 5.0, 4.55, 3.5, 2.8)
    text(4.6, 8.0, "EO (RGB)", fs=7.6, italic=True)
    text(2.3, 4.0, "Gray IR", fs=7.6, italic=True)
    text(6.75, 4.0, "Color IR (auto palette)", fs=7.6, italic=True, w=4.2)
    text(4.8, 2.75, "Multi-modal Test Images", fs=9.2, w=6.5)
    edge(eo, seg, exit=(0.5, 0), entry=((4.6 - 1.9) / 6.2, 1))
    # ---------------- 中：主幹 ----------------
    text(10.95, 17.85, "Geometry Refinement", fs=8.0, ha="left", va="top", italic=True, color="#595959", w=5.0)
    mx, mw, mh = 11.6, 8.4, 1.15
    mods = []
    for y, k, t in [(16.15, BLUE, "Foreground Box Cropping"), (14.25, BLUE, "Quad Corner Regression"),
                    (12.35, BLUE, "Per-panel Color Refinement"), (10.45, GRAY, "Structural Rules (×18)")]:
        mods.append(box(mx, y, mw, mh, *k, text=t, fs=8.8))
    for a, b in zip(mods[:-1], mods[1:]):
        edge(a, b, exit=(0.5, 1), entry=(0.5, 0))
    edge(seg, mods[0], pts=[(9.9, 15.1), (9.9, 16.72)], exit=(1, (16.9 - 15.1) / 3.6), entry=(0, 0.5))
    heads = []
    for x, k, t in [(11.4, GRAY, "Crack<br>Head"), (14.55, GRAY, "Gray Hotspot<br>Head"), (17.7, BLUE, "Color Hotspot<br>Head")]:
        heads.append((x, box(x, 6.95, 2.9, 1.25, *k, text=t, fs=7.9, lw=1.3 if k == BLUE else 1.0)))
    for x, h in heads:
        edge(mods[-1], h, pts=[(mx + mw / 2, 9.0), (x + 1.45, 9.0)], exit=(0.5, 1), entry=(0.5, 0))
    root = box(11.4, 4.75, 9.2, 1.05, *GRAY, text="Root-cause Text", fs=8.4)
    for x, h in heads:
        edge(h, root, exit=(0.5, 1), entry=((x + 1.45 - 11.4) / 9.2, 0))
    sub = box(13.6, 2.65, 4.8, 1.05, *WHITE, text="Submission JSON", fs=8.2)
    edge(root, sub, exit=(0.5, 1), entry=(0.5, 0))
    text(16.0, 1.45, "Overall Architecture", fs=9.2, w=6.0)
    # ---------------- 右上：彩色 hotspot 線索 ----------------
    def panel(x, y, w, h, title):
        box(x, y, w, h, "none", "#9A9A9A", r=0.45, lw=0.8, dashed="4 2.5")
        text(x + 0.3, y + h - 0.25, title, fs=8.6, ha="left", va="top", italic=True, w=w - 0.6)

    panel(22.4, 13.15, 17.3, 5.6, "Color Hotspot Cues")
    for i, c in enumerate(crops[:4]):
        image(22.9 + i * 0.3, 14.75 - i * 0.2, 1.1, 1.65, c, lw=0.5, scale=1.0, jpeg=False)
    text(23.9, 13.75, "panel crops", fs=6.6, italic=True)
    plus = circle(34.0, 15.7, 0.4, "+", fs=11)
    for r_, (lab, chips, y) in enumerate([("Judge ensemble", ["VLM ×4", "ConvNeXt", "palette-DG"], 16.75),
                                          ("Thermal / external", ["ΔT (dt)", "PV-HSD", "HSA"], 15.35),
                                          ("Overlay marker", ["Rule", "Marker CNN", "Self-train"], 13.95)]):
        text(26.05, y + 0.92, lab, fs=6.6, ha="left", italic=True, color="#595959", w=5.0)
        ids = [box(26.0 + c_ * 2.2, y, 2.05, 0.7, PASTEL[(r_ * 3 + c_) % len(PASTEL)], "#8C8C8C", text=t, fs=6.4, r=0.15, lw=0.6,
                   extra=dict(whiteSpace="nowrap", spacing=0))
               for c_, t in enumerate(chips)]
        edge(tgt=ids[0], sp=(25.15, 15.15), pts=[(25.55, 15.15), (25.55, y + 0.35)], entry=(0, 0.5), lw=0.9)
        edge(ids[-1], plus, pts=[] if r_ == 1 else [(33.2, y + 0.35), (33.2, 15.7)], exit=(1, 0.5), entry=(0, 0.5), lw=0.9, head=(r_ == 1))
    pu = box(34.9, 14.1, 1.3, 3.2, *PURP, text="PU / LLP Ranking", fs=6.6, vertical=True)
    cand = box(36.7, 14.1, 2.6, 3.2, *WHITE, text="candidate<br>hotspots<br>(ranked)", fs=7.3)
    edge(plus, pu, exit=(1, 0.5), entry=(0, 0.5))
    edge(pu, cand, exit=(1, 0.5), entry=(0, 0.5))
    # ---------------- 右中：DLLP-CNN ----------------
    panel(22.4, 6.85, 17.3, 6.0, "Deep Learning from Label Proportions (DLLP-CNN)")
    for i, c in enumerate(crops[2:6]):
        image(23.0 + i * 0.32, 8.6 - i * 0.22, 1.15, 1.75, c, lw=0.5, scale=1.0, jpeg=False)
    text(24.0, 7.55, "bag %s, |%s| = %s" % (m("B"), m("B"), m("k")), fs=7.2, w=3.2)
    net = vertex(26.2, 7.7, 2.7, 3.5, style(shape="trapezoid", perimeter="trapezoidPerimeter", direction="south", size="%.4f" % (0.85 / 3.5),
                                            fixedSize=0, whiteSpace="wrap", html=1, fillColor=BLUE[0], strokeColor=BLUE[1],
                                            strokeWidth="%.1f" % (1.1 * LW), fontFamily=FONT, fontSize="%.1f" % (8.0 * PT), fontColor="#262626"),
                 "ResNet-18")
    edge(sp=(25.3, 9.45), tp=(26.2, 9.45))   # 梯形（direction=south）的連接點會跟著旋轉，這兩條用固定端點
    for i in range(6):
        rect(29.65, 8.0 + i * 0.48, 0.75, 0.48, PASTEL[i], "#8C8C8C", lw=0.5)
    edge(sp=(28.9, 9.45), tp=(29.65, 9.45))
    pi_ = text(30.02, 11.2,"%s<sub>%s</sub>" % (m("p"), m("i")), fs=9, w=1.2)
    mu = circle(31.7, 9.45, 0.42, "μ", fs=9.5)
    edge(tgt=mu, sp=(30.4, 9.45), entry=(0, 0.5))
    pbar = m("p̄")   # p + 組合上橫線（U+0304）
    text(31.7, 8.55, "%s<sub>%s</sub>" % (pbar, m("B")), fs=9, w=1.2)
    loss = box(33.0, 8.35, 6.25, 2.2, *GRN, fs=7.8,
               text='Proportion Loss<br><span style="font-size:%.0fpx">%s = BCE(%s<sub>%s</sub>, %s<sub>%s</sub>) · √|%s|</span>'
                    % (8.6 * PT, m("L"), pbar, m("B"), m("r"), m("B"), m("B")))
    edge(mu, loss, exit=(1, 0.5), entry=(0, 0.5))
    text(26.2, 7.25, "consensus of 4 model versions → selection", fs=6.8, ha="left", italic=True, color="#595959", w=9.0)
    # ---------------- 右下：排行榜分組檢測 ----------------
    panel(22.4, 0.35, 17.3, 6.2, "Leaderboard Group Testing")
    text(23.0, 5.25, "CNN rank", fs=7.0, ha="left", italic=True, color="#595959", w=3.0)
    bx, bw = 24.9, 0.19
    segs = [(1, 10, "#9BCB7E", "≈94%"), (11, 40, "#E8A0A0", "≈15%"), (41, 60, "#9BCB7E", "≈55%")]
    for name, n, yy in [("10:10", 10, 4.45), ("40:20", 40, 3.65), ("60:30", 60, 2.85)]:
        text(24.75, yy + 0.25, name, fs=7.2, ha="right", w=1.6)
        for a, b, col, _ in segs:
            if a <= n:
                rect(bx + (a - 1) * bw, yy, (min(b, n) - a + 1) * bw, 0.5, col, "#FFFFFF")
    for a, b, col, t in segs:
        text(bx + ((a + b) / 2 - 0.5) * bw, 2.35, t, fs=6.9, w=1.6)
    text(bx + 30 * bw, 1.75, "true-hotspot rate per segment (add side)", fs=6.7, italic=True, color="#595959", w=9.0)
    s_ = circle(36.2, 3.9, 0.38, "S", fs=8)
    d_ = circle(37.55, 3.9, 0.38, "D", fs=8)
    rb = box(37.7, 5.35, 1.3, 0.75, *WHITE, text="%s<sub>%s</sub>" % (m("r"), m("B")), fs=9, r=0.28)
    edge(s_, d_, exit=(1, 0.5), entry=(0, 0.5), lw=0.9)
    edge(d_, rb, pts=[(38.35, 3.9)], exit=(1, 0.5), entry=(0.5, 1), lw=0.9)
    circle(23.35, 0.95, 0.3, "S", fs=6.8)
    text(23.8, 0.95, "Submit nested file", fs=7.0, ha="left", w=4.5)
    circle(28.6, 0.95, 0.3, "D", fs=6.8)
    text(29.05, 0.95, "Difference&nbsp; Δhotspot → %s = (Δ%s + 0.0003%s) / 0.00085%s" % (m("r"), m("h"), m("k"), m("k")), fs=7.0, ha="left", w=10.4)
    # 粗藍線：r_B → 比例損失、p_i → 候選排序（12/10 跟 report_fig_arch.py 同步：排序用的是每片機率 p_i，不是損失）
    edge(rb, loss, pts=[(38.35, 6.55), (39.45, 6.55), (39.45, 9.45)], exit=(0.5, 0), entry=(1, 0.5), color=DEEP, lw=1.6)
    edge(pi_, cand, pts=[(30.02, 11.95), (37.85, 11.95)], exit=(0.5, 0), entry=((37.85 - 36.7) / 2.6, 1), color=DEEP, lw=1.6)

    xml = ('<mxfile host="app.diagrams.net" type="device">\n<diagram id="fig-architecture" name="Architecture">\n'
           '<mxGraphModel dx="1600" dy="780" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" '
           'pageScale="1" pageWidth="%d" pageHeight="%d" math="0" shadow="0">\n<root>\n<mxCell id="0"/>\n<mxCell id="1" parent="0"/>\n%s\n'
           '</root>\n</mxGraphModel>\n</diagram>\n</mxfile>\n') % (int(40 * S), int(H * S), "\n".join(cells))
    out = os.path.join(OUT, "fig_architecture.drawio")
    open(out, "w", encoding="utf-8", newline="\n").write(xml)
    print("→ %s（%d 個物件，%.0f KB）" % (out, len(cells), os.path.getsize(out) / 1024))


if __name__ == "__main__":
    main()
