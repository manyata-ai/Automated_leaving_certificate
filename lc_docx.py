"""Leaving Certificate (.docx) generator - from notebook cell 22, returns bytes."""
import io
import re
import datetime
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

FONT = "Mangal"
PAPER = "F5EDCF"
LABEL = "EBDFB5"
RED = RGBColor(0xB0, 0x1C, 0x2E)
INK = RGBColor(0x1E, 0x1A, 0x14)
BORDER = "3A2F1E"
to_mr = str.maketrans("0123456789", "०१२३४५६७८९")

# (Marathi label, key) - used by the docx and by the on-screen preview
LC_ROWS = [
    ("विद्यार्थ्याचे पूर्ण नाव", "student_name"),
    ("आईचे नाव", "mother_name"),
    ("वडिलांचे नाव", "father_name"),
    ("जात", "caste"),
    ("जन्मस्थान", "place_of_birth"),
    ("राष्ट्रीयत्व", "nationality"),
    ("मातृभाषा", "mother_tongue"),
    ("माध्यम", "medium"),
    ("लिंग", "gender"),
    ("रक्तगट", "blood_group"),
    ("जन्मतारीख (अंकी व अक्षरी)", "__dob__"),
    ("प्रवेश क्रमांक", "admission_number"),
    ("मागील शाळेचे नाव", "previous_school"),
    ("प्रवेशाचा दिनांक व इयत्ता", "admission_date_std"),
    ("प्रगती", "progress"),
    ("वर्तणूक", "conduct"),
    ("शाळा सोडल्याचा दिनांक", "leaving_date"),
    ("कोणत्या इयत्तेत व कधीपासून शिकत आहे", "class_since"),
    ("शाळा सोडण्याचे कारण", "reason"),
    ("पालकांचा मोबाईल क्रमांक", "phone_number"),
    ("पूर्ण पत्ता", "address"),
]
TOP_ITEMS = [("अनुक्रमांक", "serial_no"), ("जनरल रजि. क्र.", "gr_no"),
             ("हजेरी क्र.", "roll_no"), ("आधार क्र.", "uid_number")]


def fmt_dob(d):
    m = re.match(r"^([०-९]{4})-([०-९]{2})-([०-९]{2})$", d or "")
    return f"{m.group(3)}/{m.group(2)}/{m.group(1)}" if m else (d or "")


def rows_for(data):
    out = []
    for label, key in LC_ROWS:
        if key == "__dob__":
            v = fmt_dob(data.get("dob", ""))
            if data.get("dob_words"):
                v = f"{v}\n{data['dob_words']}".strip()
        else:
            v = data.get(key)
        if v and v != "❌ EMPTY":
            out.append((label, v))
    return out


def top_for(data):
    return [(l, data[k]) for l, k in TOP_ITEMS if data.get(k)]


def _set_font(run, size=11, bold=False, color=INK):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = color
    rfonts = run._element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), FONT)


def _background(doc, hex_color):
    bg = OxmlElement("w:background")
    bg.set(qn("w:color"), hex_color)
    doc.element.insert(0, bg)
    doc.settings.element.insert(0, OxmlElement("w:displayBackgroundShape"))


def _shade(cell, hex_color):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_color)
    cell._tc.get_or_add_tcPr().append(shd)


def _borders(table, color=BORDER, sz=8):
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), "0"); e.set(qn("w:color"), color)
        b.append(e)
    table._tbl.tblPr.append(b)


def _para(doc, text, size=11, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, space=2, color=INK):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space)
    _set_font(p.add_run(text), size=size, bold=bold, color=color)
    return p


def _cell_text(cell, text, bold=False, size=11, align=None, color=INK):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    if align is not None:
        p.alignment = align
    _set_font(p.add_run(str(text)), size=size, bold=bold, color=color)


def build_lc(data, school_name, school_addr):
    """Returns the finished certificate as .docx bytes."""
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(1.6)
    sec.top_margin = sec.bottom_margin = Cm(1.0)
    _background(doc, PAPER)

    _para(doc, school_name, size=18, bold=True, color=RED)
    _para(doc, school_addr, size=10, space=0)
    _para(doc, "शाळा सोडल्याचा दाखला (Leaving Certificate)", size=13, bold=True, space=4)

    top = top_for(data)
    if top:
        t = doc.add_table(rows=1, cols=len(top))
        _borders(t)
        for c, (lab, val) in zip(t.rows[0].cells, top):
            _shade(c, PAPER)
            _cell_text(c, f"{lab}: {val}", bold=True, size=10)
        _para(doc, "", size=2, space=0)

    table = doc.add_table(rows=0, cols=2)
    _borders(table)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for label, value in rows_for(data):
        r = table.add_row()
        r.height = Cm(0.8)
        c0, c1 = r.cells
        c0.width, c1.width = Cm(6.4), Cm(11.4)
        _shade(c0, LABEL); _shade(c1, PAPER)
        _cell_text(c0, label, bold=True)
        _cell_text(c1, value)

    _para(doc, "", size=4, space=0)
    _para(doc, "वरील माहिती जनरल रजिस्टरनुसार बरोबर असल्याचे प्रमाणित करण्यात येते.",
          size=10, bold=True, space=4, color=RED)
    today = datetime.date.today().strftime("%d-%m-%Y").translate(to_mr)
    _para(doc, f"दिनांक: {today}", size=10, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, space=18)

    sign = doc.add_table(rows=1, cols=3)
    for c, t, al in zip(sign.rows[0].cells, ["वर्गशिक्षक", "लिपिक", "मुख्याध्यापक"],
                        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT]):
        _cell_text(c, t, bold=True, align=al)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
