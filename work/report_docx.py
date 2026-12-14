# -*- coding: utf-8 -*-
"""依主辦單位「報告撰寫說明文件」附件範本產生正式報告（12/10）。
做法：開啟主辦單位的 docx，刪去說明文字，保留附件範本（題目、隊伍資訊、九段標題、資源表、AI 聲明表、作者聯絡資料表），在各段標題下填入內容。
黃底【 】= 需由隊伍填寫或確認。內容在 report_text.py。
用法（系統 Python，需 python-docx）：python work/report_docx.py [spec=<範本路徑>] [out=report/競賽報告_太陽能板瑕疵檢測與根因分析.docx]
"""
import copy, os, re, sys
import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_COLOR_INDEX
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
from docx.shared import Pt, Cm, Emu
from docx.text.paragraph import Paragraph

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); REP = os.path.join(ROOT, "report"); sys.path.insert(0, HERE)
TEXT_W = 14.83      # 公分（21 − 3.17 − 3.0）
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


# ------------------------------------------------------------ 數學式（OMML）
def mr(t, plain=False):
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return '<m:r>%s<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="24"/></w:rPr><m:t xml:space="preserve">%s</m:t></m:r>' % ('<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else "", t)


def frac(a, b): return "<m:f><m:num>%s</m:num><m:den>%s</m:den></m:f>" % (a, b)
def sub(a, b): return "<m:sSub><m:e>%s</m:e><m:sub>%s</m:sub></m:sSub>" % (a, b)
def sup(a, b): return "<m:sSup><m:e>%s</m:e><m:sup>%s</m:sup></m:sSup>" % (a, b)
def bar(a): return '<m:acc><m:accPr><m:chr m:val="&#772;"/></m:accPr><m:e>%s</m:e></m:acc>' % a
def hat(a): return '<m:acc><m:accPr><m:chr m:val="&#770;"/></m:accPr><m:e>%s</m:e></m:acc>' % a
def summ(b, e): return '<m:nary><m:naryPr><m:chr m:val="&#8721;"/><m:limLoc m:val="undOvr"/><m:supHide m:val="1"/></m:naryPr><m:sub>%s</m:sub><m:sup/><m:e>%s</m:e></m:nary>' % (b, e)
def root(e): return '<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>%s</m:e></m:rad>' % e


# ------------------------------------------------------------ 文件元件
class Doc:
    def __init__(self, path):
        self.d = docx.Document(path); self.body = self.d.element.body; self.cur = None; self.nt = self.nf = self.ne = 0

    def run(self, p, t, size=12, bold=None, italic=None, color=None, mono=False):
        t = re.sub(r"\{([TF]):(\w+)\}", lambda m: "%s %s" % ("表" if m[1] == "T" else "圖", self.ref(m[2])), t)
        if not mono: t = re.sub(r"\$?([A-Za-z])_\{([^}]+)\}\$?", r"$\1$$_\2$", t)      # L_{inst} → 斜體 L ＋ 下標
        for part in re.split(r"(【[^】]*】|\*\*[^*]+\*\*|\$[^$]+\$)", t) if not mono else [t]:
            if not part:
                continue
            hl = part.startswith("【"); b = part.startswith("**"); mth = part.startswith("$") and not mono; part = part.strip("*") if b else part
            if mth:
                part = part.strip("$"); sb = part.startswith("_"); part = part[1:] if sb else part
            r = p.add_run(part)
            if mth: r.font.italic = not (sb and len(part) > 1); r.font.subscript = sb or None
            r.font.size = Pt(size); r.font.name = "Consolas" if mono else "Times New Roman"
            rf = r._element.get_or_add_rPr().get_or_add_rFonts(); rf.set(qn("w:eastAsia"), "標楷體"); rf.set(qn("w:hAnsi"), "Consolas" if mono else "Times New Roman"); rf.set(qn("w:cs"), "Times New Roman")
            if b or bold: r.font.bold = True
            if italic: r.font.italic = True
            if hl: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        return p

    REF = {}; USED = set()

    def ref(self, k):
        Doc.USED.add(k); return Doc.REF.get(k, "?")

    def newp(self):
        e = OxmlElement("w:p"); self.cur.addnext(e); self.cur = e; return Paragraph(e, self.d._body)

    def fmt(self, p, al=None, before=0, after=4, indent=None, keep=False, left=None, lines=1.0):
        f = p.paragraph_format; f.line_spacing = lines; f.space_before = Pt(before); f.space_after = Pt(after); f.alignment = al
        if indent is not None: f.first_line_indent = Pt(indent)
        if left is not None: f.left_indent = Cm(left)
        if keep: f.keep_with_next = True
        f.widow_control = True; return p

    def H(self, t): self.run(self.fmt(self.newp(), before=8, after=3, keep=True), t, bold=True)          # 小標題（一、二、…）
    def h(self, t): self.run(self.fmt(self.newp(), before=4, after=2, keep=True), t, bold=True)          # 次小標題（(一)、(二)…）
    def P(self, t): self.run(self.fmt(self.newp(), al=AL.JUSTIFY, indent=24), t)
    def I(self, t): self.run(self.fmt(self.newp(), al=AL.JUSTIFY, left=0.85, indent=-24, after=3), t)     # 編號條目
    def N(self, t): self.run(self.fmt(self.newp(), al=AL.LEFT, after=8), t, size=10)                      # 表註

    def code(self, lines):
        for i, l in enumerate(lines):
            p = self.newp(); self.fmt(p, al=AL.LEFT, after=6 if i == len(lines) - 1 else 0, left=0.4, keep=i < len(lines) - 1); self.run(p, l, size=9.5, mono=True)
            pPr = p._p.get_or_add_pPr(); pPr.append(parse_xml('<w:shd %s w:val="clear" w:color="auto" w:fill="F4F4F4"/>' % nsdecls("w")))

    def EQ(self, xml):
        """置中的數學式，編號靠右（表格三欄：空、式、編號）。"""
        self.ne += 1
        tb = self.tbl_raw([["", "", "(%d)" % self.ne]], [1.2, TEXT_W - 2.4, 1.2], size=12, border=False)
        c = tb.rows[0].cells[1]; p = c.paragraphs[0]; p.alignment = AL.CENTER
        p._p.append(parse_xml('<m:oMath xmlns:m="%s" %s>%s</m:oMath>' % (M_NS, nsdecls("w"), xml))); tb.rows[0].cells[2].paragraphs[0].alignment = AL.RIGHT
        for q in tb.rows[0].cells:
            q.vertical_alignment = 1; q.paragraphs[0].paragraph_format.space_before = Pt(3); q.paragraphs[0].paragraph_format.space_after = Pt(3)
        self.gap(2)

    def gap(self, pt=4):
        p = self.newp(); self.fmt(p, after=0); p.paragraph_format.line_spacing = Pt(max(pt, 1)); r = p.add_run(""); r.font.size = Pt(1)

    def tbl_raw(self, rows, widths, size=10.5, border=True, head=1, align=None):
        t = self.d.add_table(rows=0, cols=len(widths)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False; pr = t._tbl.tblPr
        if border:
            pr.append(parse_xml('<w:tblBorders %s><w:top w:val="single" w:sz="10" w:color="000000"/><w:bottom w:val="single" w:sz="10" w:color="000000"/><w:insideH w:val="single" w:sz="4" w:color="BFBFBF"/></w:tblBorders>' % nsdecls("w")))
        pr.append(parse_xml('<w:tblCellMar %s><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar>' % nsdecls("w")))
        for ri, row in enumerate(rows):
            cs = t.add_row().cells; trPr = t.rows[-1]._tr.get_or_add_trPr(); trPr.append(OxmlElement("w:cantSplit"))
            if border and ri < head: trPr.append(OxmlElement("w:tblHeader"))
            for ci, (c, x) in enumerate(zip(cs, row)):
                c.width = Cm(widths[ci]); c.vertical_alignment = 1
                for li, l in enumerate(str(x).split("\n")):
                    p = c.paragraphs[0] if li == 0 else c.add_paragraph(); p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_before = Pt(1.5 if li == 0 else 0); p.paragraph_format.space_after = Pt(1.5)
                    a = (align or {}).get(ci); p.alignment = AL.CENTER if (border and ri < head) or a == "c" else AL.LEFT
                    self.run(p, l, size=size, bold=border and ri < head)
                if border and ri < head:
                    c._tc.get_or_add_tcPr().append(parse_xml('<w:tcBorders %s><w:bottom w:val="single" w:sz="6" w:color="000000"/></w:tcBorders>' % nsdecls("w")))
        for i, w in enumerate(widths): t.columns[i].width = Cm(w)
        e = t._tbl; self.cur.addnext(e); self.cur = e; return t

    def T(self, cap, rows, widths, size=10.5, align=None, note=None, key=None):
        self.nt += 1; Doc.REF[key or cap] = self.nt; self.run(self.fmt(self.newp(), al=AL.CENTER, before=6, after=3, keep=True), "表 %d　%s" % (self.nt, cap), size=12)
        s = sum(widths); self.tbl_raw(rows, [w * TEXT_W / s for w in widths], size=size, align=align)
        if note: self.gap(2); self.N(note)
        else: self.gap(8)

    def F(self, name, cap, width=TEXT_W, key=None):
        self.nf += 1; Doc.REF[key or cap] = self.nf; p = self.newp(); self.fmt(p, al=AL.CENTER, before=6, after=3, keep=True); p.add_run().add_picture(os.path.join(REP, name), width=Cm(width))
        dp = p._p.find(".//" + qn("wp:docPr")); dp.set("descr", cap); dp.set("title", "圖 %d" % self.nf)
        self.run(self.fmt(self.newp(), al=AL.CENTER, after=10), "圖 %d　%s" % (self.nf, cap), size=12)


def main(spec, out):
    import report_text as X
    D = Doc(spec); body = D.body
    txt = lambda e: "".join(x.text or "" for x in e.iter(qn("w:t"))).strip()
    els = list(body); i0 = next(i for i, e in enumerate(els) if txt(e) == "附件")
    for e in els[:i0 + 1]: body.remove(e)                                   # 刪去說明文字，只留附件範本
    els = list(body); find = lambda s: next(e for e in body if e.tag == qn("w:p") and txt(e).startswith(s))
    title = Paragraph(find("太陽能板瑕疵檢測與根因分析比賽報告"), D.d._body)
    for r in title.runs[1:]: r._element.getparent().remove(r._element)
    title.runs[0].text = "太陽能板瑕疵檢測與根因分析比賽報告"; title.runs[0].font.size = Pt(20); title.runs[0].font.bold = True; title.paragraph_format.page_break_before = False
    def refill(s, t):
        p = Paragraph(find(s), D.d._body)
        for r in list(p.runs): r._element.getparent().remove(r._element)
        D.run(p, t); return p
    refill("隊伍：", "隊伍：【TEAM_????】"); refill("隊員：", "隊員：【請填寫所有隊員姓名，隊長以括號附註】"); refill("指導教授", "指導教授／業師：【無則刪除本行】"); refill("Private Leaderboard", X.PRIVATE_LINE)
    for s, fn in X.SECTIONS:
        e = find(s); p = Paragraph(e, D.d._body); p.paragraph_format.keep_with_next = True
        for r in p.runs: r.font.bold = True; r.font.size = Pt(14)
        p.paragraph_format.space_after = Pt(6); p.paragraph_format.space_before = Pt(12); D.cur = e; fn(D)
    for h in ("柒、", "捌、", "玖、"):
        p = Paragraph(find(h), D.d._body); p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(6); p.paragraph_format.space_before = Pt(12)
        for r in p.runs: r.font.bold = True; r.font.size = Pt(14)
    # 柒：連結
    refill("Github", "Github 或下載連結：【請填寫開放瀏覽權限的下載連結】"); D.cur = find("Github"); X.code_section(D)
    # 捌：資源表、參考文獻
    tabs = [e for e in body if e.tag == qn("w:tbl")]
    res = next(t for t in tabs if "名稱與版本" in txt(t)); fill(D, res, X.RESOURCES, 9.5)
    D.cur = find("參考文獻（APA"); X.references(D)
    # 玖：AI 聲明表
    ai = next(t for t in tabs if "工具名稱與版本" in txt(t)); fill(D, ai, X.AI_ROWS, 9)
    D.cur = ai; X.ai_notes(D)
    c = find("作者聯絡資料表"); Paragraph(c, D.d._body).paragraph_format.page_break_before = True
    for e in body.iter(qn("w:t")):                                            # 聯絡表範例列改成待填
        pass
    cp = D.d.core_properties; cp.title = "太陽能板瑕疵檢測與根因分析比賽報告"; cp.author = ""; cp.comments = ""; cp.last_modified_by = ""
    D.d.save(out); print("未引用的圖表：", [k for k in Doc.REF if k not in Doc.USED]); print("→", out, "表", D.nt, "圖", D.nf, "式", D.ne)


def fill(D, tbl, rows, size):
    """把主辦範本表格的空白列換成實際內容（保留表頭與框線）。"""
    from docx.table import Table
    t = Table(tbl, D.d._body); proto = copy.deepcopy(t.rows[1]._tr)
    for r in list(t.rows)[1:]: tbl.remove(r._tr)
    for row in rows:
        tr = copy.deepcopy(proto); tbl.append(tr); cells = Table(tbl, D.d._body).rows[-1].cells
        for c, x in zip(cells, row):
            for p in c.paragraphs[1:]: p._p.getparent().remove(p._p)
            p = c.paragraphs[0]
            for r in list(p.runs): r._element.getparent().remove(r._element)
            p.alignment = AL.LEFT; p.paragraph_format.line_spacing = 1.0; D.run(p, str(x), size=size)
    for tr in tbl.findall(qn("w:tr")):
        pr = tr.find(qn("w:trPr"))
        if pr is None: pr = OxmlElement("w:trPr"); tr.insert(0, pr)
        for h in pr.findall(qn("w:trHeight")): pr.remove(h)
        pr.append(OxmlElement("w:cantSplit"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    A = (o.get("spec", os.path.join(os.path.expanduser("~"), "Downloads", "太陽能板瑕疵檢測與根因分析_報告撰寫說明文件.docx")), o.get("out", os.path.join(REP, "競賽報告_太陽能板瑕疵檢測與根因分析.docx")))
    import report_docx as R
    R.main(*A); R.main(*A)          # 兩輪：第 1 輪取得圖表編號，第 2 輪填入引用
