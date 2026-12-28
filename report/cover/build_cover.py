"""Fill the official school cover template (BMSP) for both submission PDFs.

Input : report/cover/cover_template.docx  (original 封面.docx, untouched copy)
Output: report/cover/cover_final.docx       -> Course Report cover
        report/cover/cover_code_final.docx  -> Code Documentation cover

Only the course title line and the report-type line are translated into English;
the logo, student ID, name and class are kept exactly as in the template.
Project title and date lines are appended because the course slide requires them
on the cover page.
"""
from __future__ import annotations

import copy
from pathlib import Path

import docx
from docx.oxml.ns import qn
from docx.shared import Pt

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "cover_template.docx"
OUT = HERE / "cover_final.docx"
OUT_CODE = HERE / "cover_code_final.docx"

COURSE_EN = "Biomedical Signal Processing"
REPORT_EN = "Course Report"
CODE_EN = "Code Documentation"
PROJECT_LINE = "Project Title: EEG-Based Epileptic Seizure Detection"
DATE_LINE = "Date: December 28, 2026"


def set_run_font(run, ascii_font="Times New Roman", east_asia="黑体", size_pt=26, bold=True):
    run.font.name = ascii_font
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = rpr._add_rFonts()
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), east_asia)


def clone_paragraph_after(anchor, text: str, indent_twips: int | None = None, size_pt: float = 16,
                          ascii_font: str = "黑体"):
    """Deep-copy an existing paragraph (keeps pPr/rPr), replace its text."""
    new_p = copy.deepcopy(anchor._p)
    anchor._p.addnext(new_p)
    para = docx.text.paragraph.Paragraph(new_p, anchor._parent)
    # remove all runs except first
    runs = para.runs
    for r in runs[1:]:
        r._element.getparent().remove(r._element)
    para.runs[0].text = text
    run = para.runs[0]
    run.font.size = Pt(size_pt)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), "黑体")
    if indent_twips is not None:
        ppr = new_p.get_or_add_pPr()
        ind = ppr.find(qn("w:ind"))
        if ind is not None:
            ind.set(qn("w:firstLine"), str(indent_twips))
            ind.set(qn("w:firstLineChars"), "0")
    return para


def build(report_type_en: str, out_path: Path) -> None:
    doc = docx.Document(TEMPLATE)
    # paragraph 2: course title, paragraph 3: report type
    p_title = doc.paragraphs[2]
    p_title.runs[0].text = COURSE_EN
    for r in p_title.runs[1:]:
        r.text = ""
    set_run_font(p_title.runs[0], size_pt=26, bold=True)

    p_report = doc.paragraphs[3]
    p_report.runs[0].text = report_type_en
    for r in p_report.runs[1:]:
        r.text = ""
    set_run_font(p_report.runs[0], size_pt=26, bold=True)

    # append project title + date after 班级 paragraph (index 11 in template)
    p_class = doc.paragraphs[11]
    p_proj = clone_paragraph_after(p_class, PROJECT_LINE, indent_twips=1300, size_pt=15, ascii_font="Times New Roman")
    clone_paragraph_after(p_proj, DATE_LINE, indent_twips=1300, size_pt=15, ascii_font="Times New Roman")

    doc.save(out_path)
    print("Saved", out_path)


def main():
    build(REPORT_EN, OUT)
    build(CODE_EN, OUT_CODE)


if __name__ == "__main__":
    main()