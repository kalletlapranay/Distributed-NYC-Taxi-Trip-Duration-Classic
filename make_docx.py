"""Convert REPORT.md -> REPORT.docx (headings, tables, lists, code, quotes, bold, figures)."""
import re, os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

BASE = "/Users/intern1/Desktop/VK"
SRC, OUT, FIGDIR = f"{BASE}/REPORT.md", f"{BASE}/REPORT.docx", f"{BASE}/output/figures"
FIGMAP = {
    "confusion_matrices.png": "Figure 5.1 — Confusion matrices (all four models)",
    "roc_curves.png": "Figure 5.2 — ROC curves (model comparison)",
    "pr_curves.png": "Figure 5.3 — Precision–Recall curves (model comparison)",
    "feature_importance.png": "Figure 5.4 — Top-15 feature importances (GBT)",
}

doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10.5)

def add_runs(p, text):
    # bold via **...**
    for i, seg in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if seg == "":
            continue
        r = p.add_run(seg)
        if i % 2 == 1:
            r.bold = True

def add_table(rows):
    cols = len(rows[0])
    t = doc.add_table(rows=0, cols=cols)
    t.style = "Light Grid Accent 1"
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, val in enumerate(row[:cols]):
            cells[ci].text = ""
            p = cells[ci].paragraphs[0]
            add_runs(p, val.strip())
            for run in p.runs:
                run.font.size = Pt(9)
                if ri == 0:
                    run.bold = True

with open(SRC) as fh:
    lines = fh.readlines()

inserted_figs = set()
i = 0
in_code = False
code_buf = []
while i < len(lines):
    raw = lines[i].rstrip("\n")
    line = raw.strip()

    # code fences
    if line.startswith("```"):
        if in_code:
            p = doc.add_paragraph()
            r = p.add_run("\n".join(code_buf))
            r.font.name = "Consolas"; r.font.size = Pt(8.5)
            r.font.color.rgb = RGBColor(0x1a, 0x1a, 0x1a)
            code_buf = []; in_code = False
        else:
            in_code = True
        i += 1; continue
    if in_code:
        code_buf.append(raw); i += 1; continue

    # tables (consecutive | lines)
    if line.startswith("|") and line.endswith("|"):
        block = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            block.append(lines[i].strip()); i += 1
        rows = []
        for b in block:
            if re.match(r"^\|[\s:\-\|]+\|$", b):  # separator row
                continue
            cells = [c for c in b.strip("|").split("|")]
            rows.append(cells)
        if rows:
            add_table(rows)
        doc.add_paragraph()
        continue

    # headings
    if line.startswith("#"):
        m = re.match(r"^(#+)\s*(.*)$", line)
        lvl = min(len(m.group(1)), 4)
        doc.add_heading(m.group(2), level=lvl)
        i += 1; continue

    # horizontal rule
    if line in ("---", "***", "___"):
        doc.add_paragraph().add_run("―" * 30).font.color.rgb = RGBColor(0xaa,0xaa,0xaa)
        i += 1; continue

    # blockquote
    if line.startswith(">"):
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.3)
        add_runs(p, line.lstrip(">").strip())
        for r in p.runs: r.italic = True
        i += 1; continue

    # list items
    if re.match(r"^[-*]\s+\[.\]\s+", line):  # checkbox
        p = doc.add_paragraph(style="List Bullet")
        add_runs(p, re.sub(r"^[-*]\s+\[(.)\]\s+", lambda m: ("✔ " if m.group(1).strip() else "☐ "), line))
        i += 1; continue
    if re.match(r"^[-*]\s+", line):
        p = doc.add_paragraph(style="List Bullet"); add_runs(p, line[2:].strip()); i += 1; continue
    if re.match(r"^\d+\.\s+", line):
        p = doc.add_paragraph(style="List Number"); add_runs(p, re.sub(r"^\d+\.\s+","",line)); i += 1; continue

    # blank
    if line == "":
        i += 1; continue

    # paragraph
    p = doc.add_paragraph(); add_runs(p, line)

    # embed figure if a known png path is referenced
    for fn, cap in FIGMAP.items():
        if fn in line and fn not in inserted_figs and os.path.exists(f"{FIGDIR}/{fn}"):
            doc.add_picture(f"{FIGDIR}/{fn}", width=Inches(5.5))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp = doc.add_paragraph(); cr = cp.add_run(cap); cr.italic = True; cr.font.size = Pt(9)
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            inserted_figs.add(fn)
    i += 1

doc.save(OUT)
print("Wrote", OUT, "| figures embedded:", sorted(inserted_figs))
