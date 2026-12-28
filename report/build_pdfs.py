"""Build the two submission PDFs.

1. report/BMSP_Report_2315104042_ZuJunzhe.pdf
   = official school cover (report/cover/cover.pdf, exported from Word)
     + English report body (report/report.html rendered by headless Chrome/Edge)

2. docs/BMSP_CodeDocumentation_2315104042_ZuJunzhe.pdf
   = official school cover (report/cover/cover_code.pdf, exported from Word)
     + README.md rendered to HTML and printed to PDF

The cover PDFs are produced from report/cover/cover_final.docx and
cover_code_final.docx (see build_cover.py and the Word export step described in
report/cover/README_cover.txt). If a cover PDF is missing, this script stops and
tells you how to regenerate it.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
REPORT_HTML = ROOT / "report" / "report.html"
COVER_PDF = ROOT / "report" / "cover" / "cover.pdf"
REPORT_PDF = ROOT / "report" / "BMSP_Report_2315104042_ZuJunzhe.pdf"
CODE_COVER_PDF = ROOT / "report" / "cover" / "cover_code.pdf"
README_MD = ROOT / "README.md"
DOC_HTML = ROOT / "docs" / "code_documentation.html"
DOC_PDF = ROOT / "docs" / "BMSP_CodeDocumentation_2315104042_ZuJunzhe.pdf"

BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
MAC_OR_LINUX_CANDIDATES = ["google-chrome", "chromium", "chromium-browser", "microsoft-edge"]

DOC_CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", "Times New Roman", "SimSun", sans-serif; font-size: 10.2pt; line-height: 1.5; color: #1b1f24; }
h1 { font-size: 19pt; color: #1f3a5f; border-bottom: 2px solid #1f3a5f; padding-bottom: 6px; margin-top: 0; }
h2 { font-size: 13.5pt; color: #1f3a5f; border-bottom: 1px solid #c9d3e0; padding-bottom: 3px; margin-top: 20px; page-break-after: avoid; }
h3 { font-size: 11.3pt; color: #1f3a5f; margin-top: 14px; page-break-after: avoid; }
p, li { text-align: justify; }
p:has(+ table), p:has(+ pre) { page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 9.2pt; margin: 8px 0 10px 0; page-break-inside: avoid; }
th { background: #1f3a5f; color: #fff; padding: 4px 6px; }
td { border-bottom: 1px solid #d6dde6; padding: 3px 6px; }
tr:nth-child(even) td { background: #f5f8fb; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt; background: #f0f2f5; padding: 0 2px; border-radius: 2px; }
pre { background: #f4f6f9; border: 1px solid #dce2ea; border-left: 3px solid #1f3a5f; padding: 8px 10px; font-size: 8.6pt; line-height: 1.35; overflow: hidden; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { margin: 6px 0; padding: 6px 10px; background: #fffbe8; border-left: 3px solid #d9c66a; color: #444; }
a { color: #1f4e8c; text-decoration: none; }
hr { border: none; border-top: 1px solid #c9d3e0; margin: 14px 0; }
"""


def find_browser() -> str:
    for p in BROWSER_CANDIDATES:
        if Path(p).exists():
            return p
    for name in MAC_OR_LINUX_CANDIDATES:
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("No Chrome/Edge browser found for HTML->PDF conversion.")


def html_to_pdf(html_path: Path, pdf_path: Path, browser: str) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile}",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if not pdf_path.exists():
            raise RuntimeError(f"PDF was not created.\nstdout: {proc.stdout}\nstderr: {proc.stderr}")


def merge_pdfs(parts: list[Path], out_pdf: Path, meta: dict | None = None) -> None:
    writer = PdfWriter()
    for part in parts:
        for page in PdfReader(str(part)).pages:
            writer.add_page(page)
    writer.add_metadata(meta or {})
    with open(out_pdf, "wb") as f:
        writer.write(f)


def build_report(browser: str) -> None:
    if not COVER_PDF.exists():
        raise FileNotFoundError(f"Cover PDF not found: {COVER_PDF}. Run build_cover.py and export cover_final.docx to PDF with Word first.")
    with tempfile.TemporaryDirectory() as td:
        body_pdf = Path(td) / "body.pdf"
        html_to_pdf(REPORT_HTML, body_pdf, browser)
        merge_pdfs([COVER_PDF, body_pdf], REPORT_PDF, {
            "/Title": "EEG-Based Epileptic Seizure Detection Using Time-Frequency Features and Classical Machine Learning",
            "/Author": "Junzhe Zu (2315104042)",
            "/Subject": "Biomedical Signal Processing - Course Report",
        })
    print(f"OK  {REPORT_PDF}  ({REPORT_PDF.stat().st_size / 1024:.0f} KB, {len(PdfReader(str(REPORT_PDF)).pages)} pages)")


def build_doc_pdf(browser: str) -> None:
    if not CODE_COVER_PDF.exists():
        raise FileNotFoundError(f"Cover PDF not found: {CODE_COVER_PDF}. Run build_cover.py and export cover_code_final.docx to PDF with Word first.")
    with tempfile.TemporaryDirectory() as td:
        body_pdf = Path(td) / "doc_body.pdf"
        html_to_pdf(DOC_HTML, body_pdf, browser)
        merge_pdfs([CODE_COVER_PDF, body_pdf], DOC_PDF, {
            "/Title": "Code Documentation / README - EEG-Based Epileptic Seizure Detection",
            "/Author": "Junzhe Zu (2315104042)",
            "/Subject": "Biomedical Signal Processing - Code Documentation",
        })
    print(f"OK  {DOC_PDF}  ({DOC_PDF.stat().st_size / 1024:.0f} KB, {len(PdfReader(str(DOC_PDF)).pages)} pages)")


def build_readme_html() -> None:
    md_text = README_MD.read_text(encoding="utf-8")
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Code Documentation - EEG-based Epileptic Seizure Detection</title>
<style>{DOC_CSS}</style></head>
<body>
{body}
</body></html>"""
    DOC_HTML.parent.mkdir(parents=True, exist_ok=True)
    DOC_HTML.write_text(html, encoding="utf-8")


def main() -> None:
    browser = find_browser()
    print("Using browser:", browser)
    build_report(browser)
    build_readme_html()
    build_doc_pdf(browser)


if __name__ == "__main__":
    main()