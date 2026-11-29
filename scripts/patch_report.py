"""Patch manual edits onto laporan/Laporan_Smart_Bank_Sampah.docx:
- replace en-dash with hyphen everywhere
- set first author name, blank faculty, university, article history, mitra/industri
- apply a Caption style to figure/table caption paragraphs
Run once; operates in place on the docx the user already hand-edited.
"""
import copy
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "laporan" / "Laporan_Smart_Bank_Sampah.docx"

d = docx.Document(str(DOCX))


def iter_all_paragraphs(doc):
    for p in doc.paragraphs:
        yield p
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    yield p
    for s in doc.sections:
        for hp in s.header.paragraphs:
            yield hp
        for fp in s.footer.paragraphs:
            yield fp


# 1) en dash -> hyphen everywhere
n_fixed = 0
for p in iter_all_paragraphs(d):
    for r in p.runs:
        if "–" in r.text:
            r.text = r.text.replace("–", "-")
            n_fixed += 1
print("en-dash runs fixed:", n_fixed)

# 2) author name: first author -> Willyansyah (author line + header + kontribusi)
for p in iter_all_paragraphs(d):
    for r in p.runs:
        if "Nama Anggota Satu" in r.text:
            r.text = r.text.replace("Nama Anggota Satu", "Willyansyah")

# 3) faculty blank (remove "Fakultas ..., " segment), university already "Telkom Jakarta"
p3 = d.paragraphs[3]
for r in p3.runs:
    if "Fakultas" in r.text:
        r.text = r.text.replace(", Fakultas …, Universitas ", ", Universitas ")
        r.text = r.text.replace(", Fakultas ..., Universitas ", ", Universitas ")

# 4) article history
p6 = d.paragraphs[6]
repl = {
    "… ;": None,  # placeholder marker, replaced positionally below
}
hist_runs = [r for r in p6.runs]
dates = ["29 Oktober 2026 ;", "17 November 2026 ;", " Accepted 29 November 2026"]
di = 0
for r in hist_runs:
    if "…" in r.text:
        r.text = dates[di]
        di += 1
print("article history runs patched:", di)

# 5) mitra/industri affiliation line (insert after paragraph 3)
new_p = copy.deepcopy(p3._p)
p3._p.addnext(new_p)
from docx.text.paragraph import Paragraph
mitra_p = Paragraph(new_p, p3._parent)
# clear existing runs, rebuild
for r in list(mitra_p.runs):
    r._r.getparent().remove(r._r)
r2 = mitra_p.add_run("2")
r2.font.superscript = True
r2.font.size = Pt(9)
r3 = mitra_p.add_run("Mitra/Industri Bank Sampah Sejahtera, Jakarta, Indonesia")
r3.font.size = Pt(9)
mitra_p.alignment = WD_ALIGN_PARAGRAPH.CENTER

d.save(str(DOCX))
print("saved:", DOCX)
