#!/usr/bin/env python3
"""
Apply IEEE presentation to the pandoc output.

  * US Letter, IEEE margins, Times New Roman 10 pt, justified body
  * two-column layout, with the wide tables and the architecture figure
    placed in full-width one-column sections (continuous section breaks),
    which is how the IEEE Word template handles table* and figure*
  * Roman-numbered section headings, lettered subsection headings
  * 8 pt table text with a bold header row and IEEE three-line rules

Usage:  python format_docx.py in.docx out.docx
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
UNNUMBERED = {"references", "acknowledgement", "acknowledgment"}

# tables that are too wide for a 3.4" column and must span both columns.
# 1-based, matching the TABLE n. captions.
WIDE_TABLES = {1, 3, 6, 7}


# --------------------------------------------------------------------------- #
# low-level helpers
# --------------------------------------------------------------------------- #

def set_cols(sect_pr, num: int, space_twips: int = 360) -> None:
    """Set the column count on a <w:sectPr>."""
    for old in sect_pr.findall(qn("w:cols")):
        sect_pr.remove(old)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(space_twips))
    cols.set(qn("w:equalWidth"), "1")
    sect_pr.append(cols)


def page_setup(sect_pr) -> None:
    """US Letter with IEEE margins."""
    def el(tag, **attrs):
        for old in sect_pr.findall(qn(tag)):
            sect_pr.remove(old)
        e = OxmlElement(tag)
        for k, v in attrs.items():
            e.set(qn(f"w:{k}"), str(v))
        sect_pr.append(e)
        return e

    el("w:pgSz", w=12240, h=15840)          # 8.5 x 11 in, in twips
    el("w:pgMar", top=1080, bottom=1440, left=900, right=900,
       header=720, footer=720, gutter=0)


def make_sect_pr(num_cols: int) -> "OxmlElement":
    """A continuous section break with the given column count."""
    sect_pr = OxmlElement("w:sectPr")
    typ = OxmlElement("w:type")
    typ.set(qn("w:val"), "continuous")
    sect_pr.append(typ)
    page_setup(sect_pr)
    set_cols(sect_pr, num_cols)
    return sect_pr


def break_paragraph(body, index: int, num_cols: int) -> None:
    """Insert an empty paragraph carrying a section break at `index`."""
    p = OxmlElement("w:p")
    p_pr = OxmlElement("w:pPr")
    p_pr.append(make_sect_pr(num_cols))
    p.append(p_pr)
    body.insert(index, p)


# --------------------------------------------------------------------------- #
# formatting passes
# --------------------------------------------------------------------------- #

def style_base(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), "Times New Roman")
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.0
    normal.paragraph_format.first_line_indent = Inches(0.2)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name in ("Body Text", "First Paragraph", "Compact"):
        if name in [s.name for s in doc.styles]:
            st = doc.styles[name]
            st.font.name = "Times New Roman"
            st.font.size = Pt(10)
            st.paragraph_format.space_after = Pt(0)
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def style_headings(doc: Document) -> None:
    sec_no, sub_no = 0, 0
    for p in doc.paragraphs:
        name = p.style.name
        if name == "Heading 1":
            text = p.text.strip()
            if text.lower() in UNNUMBERED:
                label = ""
            else:
                sec_no += 1
                sub_no = 0
                label = f"{ROMAN[sec_no] if sec_no < len(ROMAN) else sec_no}. "
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(10)
                r.font.bold = True
                r.font.all_caps = False
                r.font.color.rgb = RGBColor(0, 0, 0)
            if p.runs and label:
                p.runs[0].text = label + p.runs[0].text
        elif name == "Heading 2":
            sub_no += 1
            letter = chr(ord("A") + sub_no - 1)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(10)
                r.font.bold = False
                r.font.italic = True
                r.font.color.rgb = RGBColor(0, 0, 0)
            if p.runs:
                p.runs[0].text = f"{letter}. " + p.runs[0].text
        elif name == "Heading 3":
            p.paragraph_format.space_before = Pt(6)
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(10)
                r.font.italic = True
                r.font.color.rgb = RGBColor(0, 0, 0)


def style_titleblock(doc: Document) -> None:
    ps = doc.paragraphs
    if not ps:
        return
    # title
    ps[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    ps[0].paragraph_format.space_after = Pt(10)
    for r in ps[0].runs:
        r.font.size = Pt(18)
        r.font.bold = True
        r.font.name = "Times New Roman"
    # author block: the four lines before the abstract
    for p in ps[1:6]:
        if p.text.startswith("Abstract"):
            break
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.size = Pt(11)
    for p in ps[:12]:
        if p.text.startswith(("Abstract", "Index Terms")):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(6)
            for r in p.runs:
                r.font.size = Pt(9)
                r.font.bold = True if r.text.startswith(("Abstract", "Index")) else r.font.bold
                r.font.italic = True


def set_cell_borders(cell, top=False, bottom=False) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:tcBorders")):
        tc_pr.remove(old)
    borders = OxmlElement("w:tcBorders")
    for edge, on in (("top", top), ("bottom", bottom)):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single" if on else "nil")
        if on:
            e.set(qn("w:sz"), "6")
            e.set(qn("w:color"), "000000")
        borders.append(e)
    for edge in ("left", "right"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "nil")
        borders.append(e)
    tc_pr.append(borders)


def fit_table_to_column(table) -> None:
    """Make a table occupy exactly the width of whatever column holds it.

    Without this, pandoc's tables keep the widths implied by the LaTeX
    column specification, which are wider than a two-column text column, and
    the right-hand columns run off the edge of the page.
    """
    tbl_pr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        for old in tbl_pr.findall(qn(tag)):
            tbl_pr.remove(old)
    w = OxmlElement("w:tblW")
    w.set(qn("w:type"), "pct")
    w.set(qn("w:w"), "5000")          # 5000 fiftieths of a percent = 100%
    tbl_pr.append(w)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "autofit")
    tbl_pr.append(layout)
    # cell-level widths must go, or they override the table width
    for row in table.rows:
        for cell in row.cells:
            tc_pr = cell._tc.get_or_add_tcPr()
            for old in tc_pr.findall(qn("w:tcW")):
                tc_pr.remove(old)


def style_tables(doc: Document) -> None:
    for t in doc.tables:
        t.autofit = True
        fit_table_to_column(t)
        n_rows = len(t.rows)
        for i, row in enumerate(t.rows):
            for cell in row.cells:
                # IEEE three-line rule: above and below the header, and at the
                # foot of the table; nothing in between
                set_cell_borders(cell, top=(i == 0), bottom=(i == 0 or i == n_rows - 1))
                for p in cell.paragraphs:
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.0
                    for r in p.runs:
                        r.font.name = "Times New Roman"
                        r.font.size = Pt(8)
                        if i == 0:
                            r.font.bold = True


def style_captions(doc: Document) -> None:
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt.startswith("TABLE ") or txt.startswith("Fig. "):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            for r in p.runs:
                r.font.size = Pt(8)
                r.font.name = "Times New Roman"


def apply_columns(doc: Document) -> None:
    """Two columns throughout, except around the wide tables and the figure."""
    body = doc.element.body

    # the title and author block span the full page width; the two-column
    # body starts at the abstract
    for p in doc.paragraphs:
        if p.text.strip().startswith("Abstract"):
            idx = list(body).index(p._p)
            break_paragraph(body, idx, 1)
            break

    children = list(body)

    # locate wide tables by the caption paragraph that precedes them
    targets = []           # (start_index, end_index) spans to make full width
    table_no = 0
    for i, child in enumerate(children):
        if child.tag != qn("w:tbl"):
            continue
        table_no += 1
        if table_no not in WIDE_TABLES:
            continue
        start = i
        # pull in the caption paragraph immediately above, if there is one
        if i > 0 and children[i - 1].tag == qn("w:p"):
            prev_text = "".join(children[i - 1].itertext()).strip()
            if prev_text.startswith("TABLE "):
                start = i - 1
        targets.append((start, i))

    # the architecture figure: the paragraph holding the drawing
    for i, child in enumerate(children):
        if child.tag == qn("w:p") and child.findall(".//" + qn("w:drawing")):
            end = i
            if i + 1 < len(children) and children[i + 1].tag == qn("w:p"):
                if "".join(children[i + 1].itertext()).strip().startswith("Fig."):
                    end = i + 1
            targets.append((i, end))
            break

    # insert breaks from the bottom up so earlier indices stay valid
    for start, end in sorted(targets, reverse=True):
        after = end + 1
        if after < len(children):
            idx_after = list(body).index(children[after])
            break_paragraph(body, idx_after, 1)      # close the 1-column span
        idx_start = list(body).index(children[start])
        break_paragraph(body, idx_start, 2)          # close the 2-column span

    # the document's final sectPr governs the last section
    final = body.find(qn("w:sectPr"))
    if final is None:
        final = make_sect_pr(2)
        body.append(final)
    else:
        page_setup(final)
        set_cols(final, 2)


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    doc = Document(src)

    style_base(doc)
    style_titleblock(doc)
    style_headings(doc)
    style_tables(doc)
    style_captions(doc)
    apply_columns(doc)

    # scale the figure to the full text width of a one-column section
    for shape in doc.inline_shapes:
        w = Inches(7.0)
        ratio = shape.height / shape.width
        shape.width = w
        shape.height = int(w * ratio)

    doc.save(dst)
    print(f"formatted -> {dst} ({Path(dst).stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
