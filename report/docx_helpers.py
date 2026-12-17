"""python-docx helpers for a thesis-style Chinese report (cover, TOC, page numbers,
three-line tables, figures with captions, CJK fonts)."""
from __future__ import annotations

import re
from typing import Iterable, Sequence

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


# ---------------------------------------------------------------------------
# fonts
# ---------------------------------------------------------------------------
def set_run_font(run, size=12, bold=False, cn="宋体", en="Times New Roman", color=None, italic=False):
    run.font.name = en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)


def _style_font(style, size, size_pt=None, bold=False, cn="黑体", en="Times New Roman"):
    style.font.name = en
    style.element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)


def init_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = sec.right_margin = Cm(3.0)
    sec.header_distance = Cm(1.5)
    sec.footer_distance = Cm(1.5)

    st = doc.styles["Normal"]
    _style_font(st, 12, cn="宋体", en="Times New Roman")
    st.paragraph_format.line_spacing = 1.5
    st.paragraph_format.space_after = Pt(0)
    st.paragraph_format.space_before = Pt(0)

    for lvl, size in [(1, 16), (2, 14), (3, 12)]:
        hs = doc.styles[f"Heading {lvl}"]
        _style_font(hs, size, bold=True, cn="黑体", en="Times New Roman")
        hs.paragraph_format.space_before = Pt(18 if lvl == 1 else 12)
        hs.paragraph_format.space_after = Pt(8 if lvl == 1 else 6)
        hs.paragraph_format.line_spacing = 1.3
        hs.paragraph_format.keep_with_next = True
    return doc


# ---------------------------------------------------------------------------
# fields / sections
# ---------------------------------------------------------------------------
def _add_field(paragraph, instr, placeholder="1"):
    r1 = paragraph.add_run()
    fc1 = OxmlElement("w:fldChar"); fc1.set(qn("w:fldCharType"), "begin"); r1._element.append(fc1)
    r2 = paragraph.add_run()
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {instr} "
    r2._element.append(it)
    r3 = paragraph.add_run()
    fc2 = OxmlElement("w:fldChar"); fc2.set(qn("w:fldCharType"), "separate"); r3._element.append(fc2)
    r4 = paragraph.add_run(placeholder)
    r5 = paragraph.add_run()
    fc3 = OxmlElement("w:fldChar"); fc3.set(qn("w:fldCharType"), "end"); r5._element.append(fc3)
    return [r1, r2, r3, r4, r5]


def set_page_numbering(section, fmt="decimal", start=1):
    """w:pgNumType fmt=decimal|lowerRoman|upperRoman, start=N."""
    sectPr = section._sectPr
    for e in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(e)
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))
    sectPr.append(pg)


def add_footer_page_number(section, size=9):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    runs = _add_field(p, "PAGE", "1")
    for r in runs:
        set_run_font(r, size=size, cn="宋体")


def clear_footer(section):
    section.footer.is_linked_to_previous = False
    for p in section.footer.paragraphs:
        for r in list(p.runs):
            r._element.getparent().remove(r._element)


def add_header_text(section, text, size=9):
    section.header.is_linked_to_previous = False
    p = section.header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, size=size, cn="宋体", color=(90, 90, 90))
    # bottom border on header paragraph
    pPr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single"); bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1"); bottom.set(qn("w:color"), "808080")
    pbdr.append(bottom); pPr.append(pbdr)


def add_toc(doc, levels="1-3"):
    p = doc.add_paragraph()
    _add_field(p, f'TOC \\o "{levels}" \\h \\z \\u',
               placeholder="（在 Word 中右键“更新域”生成目录；PDF 已自动更新）")
    return p


# ---------------------------------------------------------------------------
# paragraphs / headings
# ---------------------------------------------------------------------------
_TOKEN = re.compile(r"(\*\*.+?\*\*)")


def add_para(doc, text: str, indent=True, size=12, bold=False, align="justify",
             space_after=0, line_spacing=1.5, cn="宋体", color=None, keep_with_next=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    if align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "left":
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.keep_with_next = keep_with_next
    for tok in _TOKEN.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2]); set_run_font(r, size=size, bold=True, cn=cn, color=color)
        else:
            r = p.add_run(tok); set_run_font(r, size=size, bold=bold, cn=cn, color=color)
    return p


def add_bullets(doc, items: Sequence[str], size=12, marker="•"):
    for it in items:
        p = add_para(doc, f"{marker} {it}", indent=False, size=size, align="left")
        p.paragraph_format.left_indent = Pt(size * 2)
        p.paragraph_format.first_line_indent = Pt(-size)


def add_heading(doc, text, level=1):
    h = doc.add_heading(level=level)
    r = h.add_run(text)
    set_run_font(r, size={1: 16, 2: 14, 3: 12}[level], bold=True, cn="黑体", en="Times New Roman")
    # remove theme colour inheritance
    r.font.color.rgb = RGBColor(0, 0, 0)
    return h


def add_caption(doc, text, above=False, size=10.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3 if not above else 6)
    p.paragraph_format.space_after = Pt(6 if not above else 3)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = above
    r = p.add_run(text)
    set_run_font(r, size=size, bold=False, cn="宋体")
    return p


def add_figure(doc, path, caption, width_cm=14.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    add_caption(doc, caption, above=False)


# ---------------------------------------------------------------------------
# three-line tables
# ---------------------------------------------------------------------------
def _set_cell_border(cell, **kwargs):
    """kwargs: top/bottom/left/right = (val, sz, color) or None."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right"):
        if edge in kwargs:
            spec = kwargs[edge]
            el = tcBorders.find(qn(f"w:{edge}"))
            if el is None:
                el = OxmlElement(f"w:{edge}")
                tcBorders.append(el)
            if spec is None:
                el.set(qn("w:val"), "nil")
            else:
                val, sz, color = spec
                el.set(qn("w:val"), val); el.set(qn("w:sz"), str(sz))
                el.set(qn("w:space"), "0"); el.set(qn("w:color"), color)


def _cell_text(cell, text, size=9, bold=False, align="center", cn="宋体"):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if align == "center" else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(1.5)
    p.paragraph_format.space_after = Pt(1.5)
    r = p.add_run(str(text))
    set_run_font(r, size=size, bold=bold, cn=cn)


def add_table(doc, data, caption, col_widths=None, font_size=9, note=None,
              header_rows=1, first_col_left=False, max_width_cm=15.0):
    """data: list of rows (first `header_rows` rows are header) or pandas DataFrame."""
    if isinstance(data, pd.DataFrame):
        data = [list(data.columns)] + data.astype(str).values.tolist()
    data = [[str(c) for c in row] for row in data]
    add_caption(doc, caption, above=True)
    n_rows, n_cols = len(data), len(data[0])
    tbl = doc.add_table(rows=n_rows, cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True
    tblPr = tbl._tbl.tblPr
    # remove default borders
    for el in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(el)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "nil"); borders.append(e)
    tblPr.append(borders)

    for i, row in enumerate(data):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            is_header = i < header_rows
            align = "left" if (first_col_left and j == 0 and not is_header) else "center"
            _cell_text(cell, val, size=font_size, bold=is_header, align=align)
            top = ("single", 12, "000000") if i == 0 else None
            bottom = None
            if i == header_rows - 1:
                bottom = ("single", 6, "000000")
            if i == n_rows - 1:
                bottom = ("single", 12, "000000")
            _set_cell_border(cell, top=top, bottom=bottom, left=None, right=None)
    if col_widths is not None:
        total = sum(col_widths)
        widths_cm = [max_width_cm * w / total for w in col_widths]
        for row in tbl.rows:
            for j, cell in enumerate(row.cells):
                cell.width = Cm(widths_cm[j])
    # repeat header row on page break
    for i in range(header_rows):
        trPr = tbl.rows[i]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    # never split a single row across two pages
    for row in tbl.rows:
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); trPr.append(cs)
    if note:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(note)
        set_run_font(r, size=8.5, cn="宋体", color=(80, 80, 80))
    else:
        # spacing paragraph after table
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.0
    return tbl


def page_break(doc):
    p = doc.add_paragraph()
    run = p.add_run()
    br = OxmlElement("w:br"); br.set(qn("w:type"), "page")
    run._element.append(br)