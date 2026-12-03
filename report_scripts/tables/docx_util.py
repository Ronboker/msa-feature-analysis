"""Small helpers shared by the Word-table scripts in this folder (python-docx).

page(doc, landscape): A4 page, 2.5 cm margins; caption(doc, label, text): a table caption ("Table S1. ..."), model
names written *like this* are set in italics; table(doc, header, rows, widths_cm, font_pt): a bordered table.
"""
import re

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

FONT = "Times New Roman"


def new_document(landscape=False):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    if landscape:
        s.orientation = WD_ORIENT.LANDSCAPE
        s.page_width, s.page_height = s.page_height, s.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(s, side, Cm(2.5 if not landscape else 2.0))
    return doc


def add_runs(par, text, size=None, bold=False, italic_all=False):
    """text with *model names* in italics (or, when italic_all, upright inside an italic caption)"""
    for k, part in enumerate(re.split(r"\*([^*]+)\*", text)):
        if not part:
            continue
        r = par.add_run(part)
        r.font.name, r.bold = FONT, bold
        r.italic = (k % 2 == 1) != italic_all
        if size:
            r.font.size = Pt(size)


def caption(doc, label, text, size=11):
    p = doc.add_paragraph()
    add_runs(p, label, size=size, bold=True)
    add_runs(p, text, size=size)
    p.paragraph_format.keep_with_next = True
    return p


def _borders(table):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"), e.set(qn("w:sz"), "4"), e.set(qn("w:color"), "000000")
        b.append(e)
    tblPr.append(b)


def table(doc, header, rows, widths_cm, font_pt=8, header_pt=None, merge_first_col=False):
    """rows: lists of cell texts; with merge_first_col, equal consecutive values of column 0 are merged vertically"""
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    _borders(t)
    t.autofit = False
    for i, h in enumerate(header):
        c = t.cell(0, i)
        add_runs(c.paragraphs[0], h, size=header_pt or font_pt + 1, bold=True)
    tr = t.rows[0]._tr
    trPr = tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    for r, row in enumerate(rows, start=1):
        for i, v in enumerate(row):
            if merge_first_col and i == 0 and r > 1 and v == rows[r - 2][0]:
                continue
            add_runs(t.cell(r, i).paragraphs[0], str(v), size=font_pt, bold=(merge_first_col and i == 0))
    if merge_first_col:
        start = 1
        for r in range(2, len(rows) + 2):
            if r == len(rows) + 1 or rows[r - 1][0] != rows[start - 1][0]:
                if r - 1 > start:
                    t.cell(start, 0).merge(t.cell(r - 1, 0))
                start = r
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    set_widths(t, widths_cm)
    return t


def set_widths(t, widths_cm):
    """fixed column widths (Word reads the cell widths, LibreOffice the table grid: set both)"""
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    t._tbl.tblPr.append(layout)
    for i, w in enumerate(widths_cm):
        t.columns[i].width = Cm(w)
        for c in t.columns[i].cells:
            c.width = Cm(w)
