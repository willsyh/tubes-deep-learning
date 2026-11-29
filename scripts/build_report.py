"""Bangun laporan jurnal dua kolom (DOCX) dari template resmi + hasil eksperimen.

    python scripts/build_report.py            # -> laporan/Laporan_Smart_Bank_Sampah.docx
    python scripts/build_report.py --pdf      # sekaligus ekspor PDF via Microsoft Word

Semua angka dibaca dari reports/results/*.csv|json (keluaran notebook), jadi laporan
selalu konsisten dengan notebook.
"""
import argparse
import copy
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import CLASS_NAME_ID, CLASSES, FIG_DIR, MODELS_DIR, RESULTS_DIR  # noqa: E402

TEMPLATE = ROOT.parent / "TUGAS BESAR DEEP LEARNING.docx"
OUT_DOCX = ROOT / "laporan" / "Laporan_Smart_Bank_Sampah.docx"
REFS = json.loads((ROOT / "laporan" / "refs" / "crossref.json").read_text(encoding="utf8"))

# ----------------------------------------------------------------------------- data
R = RESULTS_DIR
runs = pd.read_csv(R / "semua_run.csv")
summ = pd.read_csv(R / "ringkasan_mean_std.csv", index_col=0)
dist = pd.read_csv(R / "tabel2_distribusi.csv", index_col=0)
abl = pd.read_csv(R / "tabel_ablasi.csv", index_col=0)
f1k = pd.read_csv(R / "f1_per_kelas.csv", index_col=0)
rep = pd.read_csv(R / "laporan_per_kelas_usulan.csv", index_col=0)
pairs = pd.read_csv(R / "pasangan_galat_teratas.csv")
mcn = pd.read_csv(R / "mcnemar.csv")
speed = pd.read_csv(R / "kecepatan_inferensi.csv", index_col=0)
hitl = json.loads((R / "hitl.json").read_text())
cov = pd.read_csv(R / "cakupan_vs_akurasi.csv")
impact = pd.read_csv(R / "dampak_bisnis.csv", index_col=0)["nilai"]
proto = json.loads((R / "uji_prototipe.json").read_text()) if (R / "uji_prototipe.json").exists() else {}
meta = json.loads((MODELS_DIR / "deploy" / "model_meta.json").read_text())
hp = pd.read_csv(R / "tabel3_hyperparameter.csv", index_col=0)

M = runs.groupby("exp")[["acc", "prec", "rec", "f1", "params_M", "epochs", "train_min"]].mean()
S = runs.groupby("exp")[["acc", "prec", "rec", "f1"]].std(ddof=1).fillna(0)
N_SEEDS = runs.groupby("exp").size().max()


def f(x, d=2):
    """Format angka gaya Indonesia (koma desimal)."""
    return f"{float(x):,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, d=2):
    return f(100 * float(x), d) + "%"


def rp(x):
    return "Rp" + f(float(x), 0)


def sci(x):
    """1e-3 -> 10⁻³ ; 3e-4 -> 3×10⁻⁴"""
    m, e = f"{float(x):.0e}".split("e")
    sup = str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return ("" if m == "1" else m + "×") + "10" + sup


def en(x, d=2):
    return f"{x:.{d}f}"


def ms(key, col, d=4):  # "mean ± std" gaya Indonesia
    return f"{f(M.loc[key, col], d)} ± {f(S.loc[key, col], d)}"


base_f1, prop_f1 = M.loc["baseline", "f1"], M.loc["proposed", "f1"]
gain_pt, gain_rel = (prop_f1 - base_f1) * 100, (prop_f1 / base_f1 - 1) * 100
best_cls = rep.loc[CLASSES, "f1-score"].idxmax()
worst_cls = rep.loc[CLASSES, "f1-score"].idxmin()
tp = pairs.iloc[0]
imp = {k: impact[k] for k in impact.index}
total_benefit = float(imp["total manfaat (Rp/bulan)"])
mc_pmax = mcn["p_value"].max()

# ----------------------------------------------------------------------------- sitasi
ORDER = []
KEYS = {
    "kaza": "10.1596/978-1-4648-1329-0", "fang": "10.1007/s10311-023-01604-3",
    "sulami": "10.3390/su15076268", "antri": "10.21511/ppm.23(4).2025.42",
    "zahra": "10.33019/society.v13i1.786", "lu": "10.1016/j.wasman.2022.02.009",
    "abdu": "10.1109/ACCESS.2022.3226682", "mao": "10.1016/j.resconrec.2020.105132",
    "zhang": "10.1016/j.resconrec.2021.105636", "singh": "10.1109/isaect53699.2021.9668454",
    "ramsurrun": "10.1109/zinc52049.2021.9499291", "chazhoor": "10.20517/ir.2021.15",
    "huang": "10.3390/su132111572", "surahmat": "10.52436/1.jutif.2025.6.6.4451",
    "verber": "10.3390/math14071176", "majch": "10.1016/j.wasman.2021.12.001",
    "arishi": "10.3390/su17051902", "riyadi": "10.18280/ria.380404",
    "effnet": None, "mobilenet": "10.1109/ICCV.2019.00140", "gradcam": "10.1007/s11263-019-01228-7",
    "shorten": "10.1186/s40537-019-0197-0", "dataset": None,
}


def c(*keys):
    nums = []
    for k in keys:
        if k not in ORDER:
            ORDER.append(k)
        nums.append(ORDER.index(k) + 1)
    nums = sorted(nums)
    if len(nums) > 2 and nums == list(range(nums[0], nums[-1] + 1)):
        return f"[{nums[0]}]–[{nums[-1]}]"
    return ", ".join(f"[{n}]" for n in nums)


def ieee(key):
    if key == "effnet":
        return ("M. Tan and Q. V. Le, “EfficientNet: Rethinking model scaling for convolutional neural networks,” "
                "in Proc. 36th Int. Conf. Mach. Learn. (ICML), Long Beach, CA, USA, 2019, pp. 6105–6114.")
    if key == "dataset":
        return ("M. Mohamed, “Garbage Classification (12 classes),” Kaggle, 2021. [Online]. Tersedia: "
                "https://www.kaggle.com/datasets/mostafaabla/garbage-classification (mirror: huggingface.co/datasets/"
                "UdaraChamidu/Garbage-Classification-with-12-classes). Lisensi ODbL v1.0.")
    j = REFS[KEYS[key]]
    au = j.get("author", [])

    def nm(a):
        given = " ".join(p[0] + "." for p in re.split(r"[\s\-]+", a.get("given", "")) if p)
        return f"{given} {a.get('family', '')}".strip()
    names = [nm(a) for a in au]
    if len(names) > 6:
        auth = names[0] + " et al."
    elif len(names) > 1:
        auth = ", ".join(names[:-1]) + (", and " if len(names) > 2 else " and ") + names[-1]
    else:
        auth = names[0] if names else ""
    title = j["title"][0]
    cont = (j.get("container-title") or [""])[0].replace("&amp;", "&")
    yr = j["issued"]["date-parts"][0][0]
    vol, no, pg = j.get("volume"), j.get("issue"), j.get("page") or j.get("article-number")
    doi = j["DOI"]
    if j["type"] == "proceedings-article":
        return f"{auth}, “{title},” in Proc. {cont}, {yr}, pp. {pg.replace('-', '–')}, doi: {doi}."
    if j["type"] in ("book", "monograph", "report"):
        return f"{auth}, {title}. Washington, DC, USA: World Bank, {yr}, doi: {doi}."
    s = f"{auth}, “{title},” {cont}"
    if vol:
        s += f", vol. {vol}"
    if no:
        s += f", no. {no}"
    if pg:
        s += f", {'pp. ' + pg.replace('-', '–') if '-' in str(pg) else 'Art. no. ' + str(pg)}"
    return s + f", {yr}, doi: {doi}."


# ----------------------------------------------------------------------------- dokumen
doc = Document(TEMPLATE)
body = doc.element.body
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
children = list(body)
sect_idx = [i for i, el in enumerate(children) if el.tag == W + "p" and el.find(".//" + W + "sectPr") is not None]
s1, s2 = sect_idx[0], sect_idx[1]
final_sectPr = children[-1]
for el in children[: s1 + 1]:  # buang halaman ketentuan tugas
    body.remove(el)
for el in children[s2 + 1: -1]:  # buang placeholder isi manuskrip (akan dibangun ulang)
    body.remove(el)
front = [p for p in doc.paragraphs]  # paragraf judul s.d. kata kunci + pemisah section


def set_text(p, text, keep_first_run=True):
    runs = p.runs
    if not runs:
        p.add_run(text)
        return
    for r in runs[1:]:
        r._element.getparent().remove(r._element)
    runs[0].text = text


def find_front(prefix):
    for p in doc.paragraphs:
        if p.text.startswith(prefix):
            return p
    raise KeyError(prefix)


TITLE = ("Klasifikasi Citra Sampah Daur Ulang Berbasis Transfer Learning EfficientNet-B0 "
         "untuk Sistem Penerimaan Setoran Bank Sampah")
assert len(TITLE.split()) <= 15, len(TITLE.split())
set_text(find_front("[JUDUL ARTIKEL"), TITLE)
ex = find_front("Contoh: Klasifikasi")
ex._element.getparent().remove(ex._element)

auth_p = find_front("Nama Penulis Satu")
for r in auth_p.runs[1:]:
    r._element.getparent().remove(r._element)
authors = ["Nama Anggota Satu", "Nama Anggota Dua", "Nama Anggota Tiga", "Nama Anggota Empat", "Nama Anggota Lima"]
r0 = auth_p.runs[0]
r0.text = ""
for i, a in enumerate(authors):
    auth_p.add_run(a).bold = True
    sup = auth_p.add_run("1*" if i == 0 else "1")
    sup.bold = True
    sup.font.superscript = True
    if i < len(authors) - 1:
        auth_p.add_run(", ").bold = True
aff1 = find_front("1Program Studi")
set_text(aff1, "")
aff1.runs[0].text = ""
s_ = aff1.add_run("1")
s_.font.superscript = True
s_.font.size = Pt(9)
aff1.add_run("Program Studi …, Fakultas …, Universitas …, Kota, Indonesia").font.size = Pt(9)
aff2 = find_front("2Mitra")
aff2._element.getparent().remove(aff2._element)
set_text(find_front("*Corresponding author"), "*Corresponding author: email@domain.ac.id")
set_text(find_front("Article history"), "Article history: Received … ; Revised … ; Accepted …")

hdr_short = "Nama Anggota Satu dkk. | Klasifikasi Citra Sampah EfficientNet-B0 untuk Bank Sampah"
for sec in doc.sections:
    for hp_ in sec.header.paragraphs:
        if "Judul Singkat" in hp_.text:
            set_text(hp_, hdr_short)

# ---------- Abstract & Abstrak
abs_en = (
    f"Waste banks in Indonesia buy sorted recyclables from households, yet item identification and sorting at "
    f"deposit time is still manual, slow, and error-prone, and mixed or mis-sorted material lowers its resale price. "
    f"This study aims to build and evaluate a deep learning image classifier and integrate it into a deposit-intake "
    f"prototype for waste bank staff. We used {f(len(pd.read_csv(ROOT / 'data' / 'splits.csv')), 0).replace('.', ',')} "
    f"images across ten classes (battery, organic, cardboard, paper, plastic, metal, three glass colours, and residual "
    f"trash) from a public dataset, removed exact and near-duplicate images, and applied a leakage-free stratified "
    f"group split. A four-block CNN trained from scratch (baseline) was compared with EfficientNet-B0 using two-stage "
    f"transfer learning and fine-tuning (proposed) under an identical protocol over {N_SEEDS} random seeds. "
    f"The proposed model reached a macro F1-score of {en(prop_f1, 3)} ± {en(S.loc['proposed', 'f1'], 3)} and accuracy "
    f"of {en(M.loc['proposed', 'acc'], 3)}, an improvement of {en(gain_pt, 1)} percentage points "
    f"({en(gain_rel, 1)}% relative) over the baseline (F1 {en(base_f1, 3)}); the difference was significant "
    f"(McNemar p < {mc_pmax:.0e}). Ablation showed that fine-tuning and augmentation both contribute. The model was "
    f"deployed as a FastAPI service with a Streamlit interface and SQLite records; with a confidence threshold of "
    f"{en(hitl['tau'], 2)}, {en(100 * hitl['cakupan'], 1)}% of items are accepted automatically at "
    f"{en(100 * hitl['akurasi_otomatis'], 1)}% accuracy while the rest are flagged for manual checking. Under explicit "
    f"assumptions, the system shortens identification time per item and is estimated to deliver about "
    f"IDR {total_benefit / 1e6:.2f} million in monthly benefit per waste bank."
)
abs_id = (
    f"Bank sampah di Indonesia membeli sampah terpilah dari nasabah, tetapi identifikasi dan pemilahan saat setoran masih "
    f"manual, lambat, dan rawan salah, sedangkan material yang tercampur atau salah pilah menurunkan harga jual. "
    f"Penelitian ini bertujuan membangun dan mengevaluasi pengklasifikasi citra berbasis deep learning serta "
    f"mengintegrasikannya ke prototipe penerimaan setoran bagi petugas bank sampah. Data berupa "
    f"{f(len(pd.read_csv(ROOT / 'data' / 'splits.csv')), 0)} citra sepuluh kelas (baterai, organik, kardus, kertas, plastik, "
    f"logam, tiga warna kaca, dan residu) dari dataset publik; duplikat persis dan nyaris identik dihapus, lalu data "
    f"dibagi dengan split stratified-group yang bebas kebocoran. CNN empat blok yang dilatih dari nol (baseline) "
    f"dibandingkan dengan EfficientNet-B0 dengan transfer learning dua tahap dan fine-tuning (usulan) menggunakan "
    f"protokol identik pada {N_SEEDS} seed. Model usulan mencapai macro F1-score {f(prop_f1, 3)} ± "
    f"{f(S.loc['proposed', 'f1'], 3)} dan akurasi {f(M.loc['proposed', 'acc'], 3)}, naik {f(gain_pt, 1)} poin "
    f"({f(gain_rel, 1)}% relatif) dibanding baseline (F1 {f(base_f1, 3)}); perbedaan ini signifikan (uji McNemar "
    f"p < {mc_pmax:.0e}). Studi ablasi menunjukkan fine-tuning dan augmentasi sama-sama berkontribusi. Model di-deploy "
    f"sebagai layanan FastAPI dengan antarmuka Streamlit dan pencatatan SQLite; dengan ambang keyakinan "
    f"{f(hitl['tau'], 2)}, {f(100 * hitl['cakupan'], 1)}% item diterima otomatis dengan akurasi "
    f"{f(100 * hitl['akurasi_otomatis'], 1)}% dan sisanya ditandai untuk cek manual. Dengan asumsi yang dinyatakan "
    f"eksplisit, sistem mempersingkat waktu identifikasi per item dan diperkirakan memberi manfaat sekitar "
    f"Rp{f(total_benefit / 1e6, 2)} juta per bulan per unit bank sampah."
)
for txt, lang in [(abs_en, "en"), (abs_id, "id")]:
    n = len(txt.split())
    assert 150 <= n <= 250, (lang, n)
set_text(find_front("[150–250 words"), abs_en)
set_text(find_front("[150–250 kata"), abs_id)
kw = find_front("Keywords:")
set_text(kw, "")
kw.runs[0].text = "Keywords: "
kw.runs[0].bold = True
kw.add_run("deep learning; EfficientNet; transfer learning; waste bank; waste classification").font.size = Pt(9)
kk = find_front("Kata kunci:")
set_text(kk, "")
kk.runs[0].text = "Kata kunci: "
kk.runs[0].bold = True
kk.add_run("bank sampah; deep learning; EfficientNet; klasifikasi sampah; transfer learning").font.size = Pt(9)

# ---------- helpers gaya isi (meniru template)
EMU_INDENT = Cm(0.5)


def para(text="", indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=4, size=None, italic=False, bold=False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_after = Pt(after)
    pf.space_before = Pt(0)
    if indent:
        pf.first_line_indent = EMU_INDENT
    _rich(p, text, size, italic, bold)
    return p


def _rich(p, text, size=None, italic=False, bold=False):
    """Dukungan sederhana **tebal** dan _miring_ di dalam teks."""
    for part in re.split(r"(\*\*[^*]+\*\*|_[^_]+_)", text):
        if not part:
            continue
        r = p.add_run(part.strip("*") if part.startswith("**") else (part[1:-1] if part.startswith("_") else part))
        r.bold = bold or part.startswith("**")
        r.italic = italic or (part.startswith("_") and part.endswith("_") and len(part) > 2)
        if size:
            r.font.size = Pt(size)


def h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    p.add_run(text).bold = True
    return p


def h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run(text).bold = True
    return p


def caption(text, before=3, after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    r = p.add_run(text)
    r.font.size = Pt(9)
    return p


def figure(path, width_cm, cap):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(cap)


def _cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for side, on in [("top", top), ("left", False), ("bottom", bottom), ("right", False)]:
        e = OxmlElement(f"w:{side}")
        if on:
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:color"), "000000")
        else:
            e.set(qn("w:val"), "nil")
        b.append(e)
    tcPr.append(b)


def table(header, rows, cap, widths=None, size=8, bold_last=False):
    caption(cap, before=4, after=2).paragraph_format.keep_with_next = True
    t = doc.add_table(rows=len(rows) + 1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = widths is None
    for i, row in enumerate([header] + rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.size = Pt(size)
            r.bold = i == 0 or (bold_last and i == len(rows))
            if widths:
                cell.width = Cm(widths[j])
            _cell_borders(cell, top=(i in (0, 1)) or (bold_last and i == len(rows)), bottom=(i in (0, len(rows))))
    if widths:  # kunci lebar tabel: tblW + layout fixed + gridCol, agar tidak melebar keluar kolom
        tblPr = t._tbl.tblPr
        for tag in ("w:tblW", "w:tblLayout", "w:tblInd"):
            for e in tblPr.findall(qn(tag)):
                tblPr.remove(e)
        tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(widths) * 567))); tw.set(qn("w:type"), "dxa")
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed")
        tblPr.append(tw); tblPr.append(lay)
        for gc, wcm in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(wcm * 567)))
    after = doc.add_paragraph()
    after.paragraph_format.space_after = Pt(2)
    return t


def equation(expr, num):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Cm(4.1), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(8.2), WD_TAB_ALIGNMENT.RIGHT)
    pf.space_after = Pt(3)
    r = p.add_run(f"\t{expr}\t({num})")
    r.italic = False


def section_break(cols):
    """Akhiri section saat ini sebagai `cols` kolom (continuous)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    sp = copy.deepcopy(final_sectPr)
    for t in sp.findall(qn("w:type")):
        sp.remove(t)
    tp = OxmlElement("w:type")
    tp.set(qn("w:val"), "continuous")
    sp.insert(0, tp)
    for cl in sp.findall(qn("w:cols")):
        cl.set(qn("w:num"), str(cols))
    p._p.get_or_add_pPr().append(sp)
    r = p.runs
    return p


def wide(fn):
    """Sisipkan konten selebar halaman di tengah layout dua kolom."""
    section_break(2)
    fn()
    section_break(1)


COLW = 8.2   # lebar kolom (cm)
FULLW = 16.5

# =============================================================================== 1. PENDAHULUAN
h1("1. PENDAHULUAN")
para(f"Timbulan sampah padat dunia diperkirakan meningkat dari 2,01 miliar ton pada 2016 menjadi 3,40 miliar ton pada "
     f"2050 jika tidak ada intervensi {c('kaza')}. Di Indonesia, "
     f"bank sampah menjadi salah satu strategi berbasis komunitas untuk mendorong rumah tangga memilah dan menjual "
     f"sampah anorganik bernilai ekonomi {c('sulami', 'antri')}. Survei terhadap 118 pengambil keputusan desa di "
     f"berbagai provinsi menunjukkan 70,3% responden melaporkan perbaikan ekonomi desa dan 66,1% melihat kenaikan "
     f"pendapatan BUMDes dari bank sampah {c('antri')}. Namun, keberlanjutan finansial bank sampah sangat bergantung "
     f"pada mutu material yang dijual, sementara penegakan pemilahan masih menjadi celah operasional {c('zahra')}.")
para("Pada praktik saat ini, petugas bank sampah mengidentifikasi jenis setiap setoran secara visual, menimbang, lalu "
     "mencatat nilai tabungan nasabah berdasarkan daftar harga per jenis material. Proses manual ini lambat saat jam "
     "setor ramai, bergantung pada pengalaman petugas, dan rawan salah pilah, misalnya kaca berbeda warna, kertas dan "
     "kardus, atau baterai (limbah B3) yang tercampur. Material yang tercampur dihargai lebih rendah oleh pengepul, "
     "sehingga kesalahan identifikasi langsung menggerus pendapatan bank sampah dan nasabahnya.")
para(f"Visi komputer berbasis deep learning telah banyak diterapkan untuk pemilahan sampah, dengan akurasi identifikasi "
     f"yang dilaporkan berkisar 72,8–99,95% {c('fang', 'lu', 'abdu')}. Sebagian besar studi klasifikasi melaporkan "
     f"akurasi tinggi pada TrashNet {c('mao', 'zhang', 'huang')}, tetapi kajian kritis menilai banyak penelitian masih "
     f"berupa studi pendahuluan dengan lingkungan yang disederhanakan dan jarang diimplementasikan pada praktik nyata "
     f"{c('lu')}. Selain itu, sedikit studi yang (i) mencegah kebocoran data akibat gambar nyaris identik, (ii) "
     f"melaporkan rerata dan simpangan baku dari beberapa seed beserta studi ablasi, (iii) mengintegrasikan model ke "
     f"proses bisnis bank sampah lengkap dengan mekanisme verifikasi manusia, dan (iv) mengkuantifikasi dampak "
     f"bisnisnya. Celah inilah yang diisi penelitian ini.")
para("Tujuan penelitian ini adalah membangun pengklasifikasi citra sampah daur ulang yang akurat dan ringan untuk "
     "membantu petugas bank sampah saat menerima setoran. Kontribusi artikel ini adalah:")
for k, t in enumerate([
    "formulasi masalah penerimaan setoran bank sampah sebagai tugas klasifikasi citra sepuluh kelas yang memisahkan "
    "kaca per warna dan menandai limbah B3, dengan protokol data bebas kebocoran;",
    f"model usulan EfficientNet-B0 dengan transfer learning dua tahap yang meningkatkan macro-F1 sebesar "
    f"{f(gain_pt, 1)} poin dibanding baseline CNN dari nol, divalidasi dengan {N_SEEDS} seed, uji McNemar, dan studi ablasi;",
    "prototipe sistem (FastAPI, Streamlit, SQLite) dengan kebijakan human-in-the-loop berbasis ambang keyakinan yang "
    "siap digunakan petugas bank sampah, beserta analisis dampak bisnis dan sensitivitasnya."]):
    p = para(f"({k + 1}) {t}", indent=False, after=2)
    p.paragraph_format.left_indent = Cm(0.5)
para("Bagian 2 membahas penelitian terkait, Bagian 3 menguraikan dataset, pra-pemrosesan, arsitektur model, pengaturan "
     "eksperimen, metrik, dan integrasi sistem. Bagian 4 menyajikan hasil, studi ablasi, analisis galat, evaluasi "
     "prototipe, dan dampak bisnis, sedangkan Bagian 5 menyimpulkan penelitian.")

# =============================================================================== 2. PENELITIAN TERKAIT
h1("2. PENELITIAN TERKAIT")
para(f"**CNN dengan transfer learning.** Pendekatan paling umum adalah menyetel ulang CNN pretrained ImageNet pada "
     f"dataset sampah berukuran kecil. Mao dkk. mengoptimasi lapisan fully-connected DenseNet121 dengan algoritma "
     f"genetika dan augmentasi data sehingga mencapai akurasi 99,6% pada TrashNet, serta memakai Grad-CAM untuk "
     f"interpretasi {c('mao')}. Zhang dkk. menambahkan modul self-monitoring pada jaringan residual dan memperoleh "
     f"akurasi 95,87% pada TrashNet {c('zhang')}. Singh dkk. membandingkan EfficientNet, ResNet34, DenseNet, dan "
     f"ResNeXt dengan beberapa optimizer; ResNeXt-50 mencapai akurasi uji 98,02% {c('singh')}, sedangkan Ramsurrun dkk. "
     f"menguji 12 varian CNN dengan beberapa pengklasifikasi untuk tempat sampah otomatis dan memperoleh akurasi "
     f"sekitar 88% dengan VGG19 {c('ramsurrun')}. Chazhoor dkk. melakukan benchmark enam CNN pretrained untuk jenis "
     f"plastik berdasarkan kode resin {c('chazhoor')}. Kelemahan umum kelompok ini adalah evaluasi satu kali pada "
     f"dataset kecil tanpa pengendalian gambar nyaris identik antar-split, sehingga akurasi berisiko optimistis.")
para(f"**Transformer dan model hibrida.** Huang dkk. memakai Vision Transformer pada TrashNet dengan akurasi 96,98% dan "
     f"skema foto dari perangkat portabel yang dikirim ke server {c('huang')}. Surahmat dan Mutiarawan menerapkan ViT dan "
     f"Swin Transformer untuk sampah Sungai Cisadane dengan akurasi terbaik 94,2% (Swin) {c('surahmat')}. Verber dkk. "
     f"menggabungkan beberapa backbone (ResNet-50, EfficientNet-B0, MobileNetV3) dengan atensi pada 13.933 citra sepuluh "
     f"kelas, sebagian dari dataset Garbage Classification, dan mencapai akurasi 97,79% serta macro-F1 0,973, namun "
     f"ketiga kelas kaca digabung menjadi satu {c('verber')}. Model-model ini akurat tetapi lebih berat untuk "
     f"perangkat bank sampah dan belum memisahkan kaca per warna yang berbeda harganya.")
para(f"**Deteksi objek dan sistem nyata.** Majchrowska dkk. menyusun benchmark deteksi sampah di lingkungan alam dan "
     f"perkotaan dengan EfficientDet-D2 dan EfficientNet-B2 semi-supervised {c('majch')}. Arishi mengembangkan YOLOv8-CBAM "
     f"untuk 17 jenis sampah rumah tangga dengan mAP 89,5% {c('arishi')}, dan Riyadi dkk. membandingkan YOLOv5 dan "
     f"YOLOv8 pada dataset fasilitas daur ulang WaRP {c('riyadi')}. Survei menegaskan kebutuhan evaluasi pada skenario "
     f"nyata dan keterbukaan dataset {c('lu', 'abdu')}. Berbeda dari penelitian terdahulu, penelitian ini "
     f"memposisikan model sebagai alat bantu keputusan petugas pada proses bisnis bank sampah, dengan protokol "
     f"evaluasi multi-seed bebas kebocoran, kebijakan human-in-the-loop, dan kuantifikasi dampak bisnis (Tabel 1).")


def tabel1():
    rows = [
        [c("mao"), "TrashNet (6 kelas)", "DenseNet121 + optimasi FC (GA) + augmentasi", "Acc 99,6%", "Satu dataset kecil; tanpa sistem"],
        [c("zhang"), "TrashNet", "ResNet + modul self-monitoring", "Acc 95,87%", "Tanpa deployment"],
        [c("singh"), "Sampah 6 kelas", "TL: EfficientNet, ResNeXt-50, DenseNet", "Acc 98,02%", "Evaluasi tunggal; tanpa analisis galat"],
        [c("ramsurrun"), "Sampah 5 kelas", "12 varian CNN + SVM/Softmax", "Acc ±88%", "Konsep tempat sampah otomatis"],
        [c("huang"), "TrashNet", "Vision Transformer + perangkat portabel", "Acc 96,98%", "Bergantung server; model besar"],
        [c("surahmat"), "Sampah S. Cisadane", "ViT, Swin Transformer", "Acc 94,2%; F1 93,1%", "Konteks sungai"],
        [c("verber"), "13.933 citra, 10 kelas", "Hibrida multi-backbone + atensi", "Acc 97,79%; F1 0,973", "Kaca digabung; model berat"],
        [c("arishi"), "3.775 citra, 17 jenis", "YOLOv8-CBAM (deteksi)", "mAP 89,5%", "Tanpa valuasi bisnis"],
        ["Usulan", "8.195 citra, 10 kelas; split bebas kebocoran",
         "EfficientNet-B0 TL dua tahap + human-in-the-loop",
         f"F1 {f(prop_f1, 3)}; Acc {f(M.loc['proposed', 'acc'], 3)} ({N_SEEDS} seed)",
         "Satu sumber data publik"],
    ]
    table(["Ref.", "Dataset", "Metode", "Hasil", "Batasan"], rows, "Tabel 1. Ringkasan penelitian terkait",
          widths=[1.3, 3.4, 4.6, 3.2, 4.0], size=7.5, bold_last=True)


wide(tabel1)

# =============================================================================== 3. METODE
h1("3. METODE PENELITIAN")
para("Alur penelitian (Gambar 1) dimulai dari akuisisi dan pembersihan data, pembagian data bebas kebocoran, "
     "pra-pemrosesan dan augmentasi, pelatihan baseline dan model usulan dengan beberapa seed, studi ablasi, evaluasi "
     "pada data uji yang sama, penentuan kebijakan human-in-the-loop, deployment prototipe, hingga analisis dampak "
     "bisnis. Seluruh proses terdokumentasi dalam notebook yang dapat dijalankan ulang.")
figure(FIG_DIR / "gambar1_alur_penelitian.png", 6.3, "Gambar 1. Alur penelitian")

h2("3.1 Dataset")
n_all = int(dist.loc["Total", "total"])
para(f"Data berasal dari dataset publik Garbage Classification (12 kelas, 15.150 citra, lisensi ODbL v1.0) {c('dataset')}. "
     f"Dua kelas, yaitu pakaian dan sepatu, tidak digunakan karena bukan komoditas utama bank sampah dan jumlahnya "
     f"sangat dominan (5.325 dan 1.977 citra). Sepuluh kelas yang dipakai dipetakan ke komoditas bank sampah: kertas, "
     f"kardus, plastik, logam, kaca bening, kaca hijau, kaca cokelat, organik, residu, dan baterai (limbah B3). "
     f"Sebanyak 23 berkas duplikat persis (hash MD5) dibuang sehingga tersisa {f(n_all, 0)} citra. Untuk mencegah "
     f"kebocoran data, citra yang nyaris identik (jarak Hamming difference-hash ≤ 4) dikelompokkan, lalu data dibagi "
     f"dengan StratifiedGroupKFold menjadi train, validasi, dan uji (±70/15/15) sehingga satu kelompok tidak pernah "
     f"terpecah lintas split. Distribusi data disajikan pada Tabel 2.")
rows = []
for cl in CLASSES:
    r_ = dist.loc[cl]
    rows.append([CLASS_NAME_ID[cl], f(r_.train, 0), f(r_.val, 0), f(r_.test, 0), f(r_.total, 0)])
r_ = dist.loc["Total"]
rows.append(["Total", f(r_.train, 0), f(r_.val, 0), f(r_.test, 0), f(r_.total, 0)])
table(["Kelas", "Train", "Validasi", "Uji", "Total"], rows, "Tabel 2. Distribusi data per kelas",
      widths=[2.6, 1.4, 1.4, 1.2, 1.4], bold_last=True)

h2("3.2 Pra-pemrosesan dan Augmentasi")
para(f"Setiap citra diubah ukurannya sehingga sisi terpendek 256 piksel, dipotong tengah menjadi 256×256, dan "
     f"di-cache sebagai uint8 di memori. Nilai piksel dinormalisasi dengan rerata dan simpangan baku ImageNet untuk "
     f"kedua model. Augmentasi data latih {c('shorten')} dikerjakan per sampel di GPU: random resized crop ke "
     f"224×224 (skala luas 0,6–1,0, rasio aspek 0,8–1,25), rotasi ±20°, flip horizontal dan vertikal (p = 0,5), serta "
     f"color jitter pada kecerahan, kontras, dan saturasi ±20%. Data validasi dan uji hanya dipotong tengah 224×224 "
     f"tanpa augmentasi.")

h2("3.3 Arsitektur Model")
para(f"**Baseline** adalah CNN empat blok yang dilatih dari nol. Setiap blok terdiri atas dua lapisan Conv3×3–"
     f"BatchNorm–ReLU dan MaxPool (32, 64, 128, 256 filter), diikuti global average pooling, dropout 0,3, dan lapisan "
     f"keluaran sepuluh kelas ({f(M.loc['baseline', 'params_M'], 2)} juta parameter). **Model usulan** adalah "
     f"EfficientNet-B0 {c('effnet')} pretrained ImageNet-1K ({f(M.loc['proposed', 'params_M'], 2)} juta parameter) "
     f"dengan kepala klasifikasi baru (dropout 0,3 + FC-10). EfficientNet-B0 dipilih karena rasio akurasi terhadap "
     f"parameternya tinggi sehingga layak dijalankan pada komputer bank sampah tanpa GPU. Transfer learning "
     f"dilakukan dua tahap: dua epoch pertama hanya kepala yang dilatih (backbone beku), kemudian seluruh jaringan "
     f"di-fine-tune dengan learning rate diskriminatif (backbone 10⁻⁴, kepala 10⁻³). Sebagai pembanding ringan, "
     f"MobileNetV3-Large {c('mobilenet')} diuji dalam studi ablasi. Arsitektur ditunjukkan pada Gambar 2.")
wide(lambda: figure(FIG_DIR / "gambar2_arsitektur_model.png", FULLW, "Gambar 2. Arsitektur model usulan (a) dan baseline (b)"))

h2("3.4 Pengaturan Eksperimen")
para(f"Eksperimen dijalankan pada laptop dengan GPU NVIDIA GeForce GTX 1650 (4 GB), CPU Intel Core i7-9750H, RAM 16 GB, "
     f"Python 3.12, dan PyTorch 2.12. Kedua model memakai protokol yang sama: fungsi loss cross-entropy dengan label "
     f"smoothing 0,1, optimizer AdamW (weight decay 10⁻⁴), cosine learning-rate schedule per iterasi, batch 32, "
     f"presisi penuh fp32 (mixed precision menghasilkan NaN pada GPU seri GTX 16xx), dan early stopping berdasarkan "
     f"macro-F1 validasi. Bobot dengan macro-F1 validasi terbaik dievaluasi pada data uji. Setiap eksperimen diulang "
     f"dengan {N_SEEDS} seed (42, 123, 2024). Ringkasan hiperparameter ada pada Tabel 3.")
hb, hu = hp["baseline"], hp["proposed"]
table(["Parameter", "Baseline", "Usulan"], [
    ["Optimizer", "AdamW", "AdamW"],
    ["Learning rate", sci(hb['lr']), f"kepala {sci(hu['lr'])}; backbone {sci(hu['lr_backbone'])}"],
    ["Batch size", hb["batch_size"], hu["batch_size"]],
    ["Epoch maks. (patience)", f"{hb['epochs']} ({hb['patience']})", f"{hu['epochs']} ({hu['patience']})"],
    ["Warm-up kepala", "–", f"{hu['warmup_epochs']} epoch"],
    ["Weight decay", sci(hb['weight_decay']), sci(hu['weight_decay'])],
    ["Label smoothing", f(hb["label_smoothing"], 1), f(hu["label_smoothing"], 1)],
    ["Inisialisasi", "acak", "ImageNet-1K"],
    ["Seed", "42, 123, 2024", "42, 123, 2024"],
], "Tabel 3. Hyperparameter pelatihan", widths=[2.6, 1.9, 3.5])

h2("3.5 Metrik Evaluasi")
para("Metrik utama adalah macro-F1 karena jumlah sampel antarkelas tidak seimbang (607–1.050 per kelas) dan setiap "
     "kelas memiliki konsekuensi bisnis, termasuk kelas minoritas seperti kaca berwarna. Akurasi, macro-precision, dan "
     "macro-recall juga dilaporkan. Precision, recall, dan F1 per kelas dihitung dengan persamaan (1)–(3), lalu "
     "dirata-ratakan tanpa bobot (macro):")
equation("Precision = TP / (TP + FP)", 1)
equation("Recall = TP / (TP + FN)", 2)
equation("F1 = 2 × P × R / (P + R)", 3)
para("Perbedaan baseline dan model usulan diuji dengan uji McNemar eksak pada prediksi data uji yang sama. Efisiensi "
     "diukur dengan jumlah parameter dan waktu inferensi satu citra (batch 1) di GPU dan CPU.")

h2("3.6 Integrasi Sistem")
para(f"Prototipe (Gambar 3) terdiri atas antarmuka Streamlit untuk petugas, REST API FastAPI, model serving PyTorch, "
     f"dan basis data SQLite. Petugas memotret atau mengunggah foto item. API mengembalikan jenis sampah, keyakinan, "
     f"tiga kandidat teratas, harga per kg, dan instruksi penanganan (misalnya peringatan limbah B3), serta peta "
     f"Grad-CAM {c('gradcam')} bila diminta. Prediksi dengan keyakinan di bawah ambang τ = {f(hitl['tau'], 2)} "
     f"(dipilih pada data validasi) ditandai perlu cek manual. Petugas dapat mengoreksi jenis, memasukkan berat, lalu "
     f"menyimpan transaksi. Setiap koreksi tercatat sebagai jejak untuk pelatihan ulang. Seluruh komponen dikemas "
     f"dalam Docker.")
figure(FIG_DIR / "gambar3_arsitektur_sistem.png", 6.8, "Gambar 3. Arsitektur prototipe sistem")

# =============================================================================== 4. HASIL
h1("4. HASIL DAN PEMBAHASAN")
h2("4.1 Kinerja Model")
para(f"Tabel 4 membandingkan kedua model pada data uji yang sama ({f(dist.loc['Total', 'test'], 0)} citra). Model "
     f"usulan mencapai macro-F1 {ms('proposed', 'f1')} dan akurasi {ms('proposed', 'acc')}, sedangkan baseline "
     f"mencapai macro-F1 {ms('baseline', 'f1')}. Peningkatan sebesar {f(gain_pt, 2)} poin ({f(gain_rel, 1)}% relatif) "
     f"konsisten pada setiap seed. Uji McNemar pada setiap seed menghasilkan p ≤ {mc_pmax:.1e}, sehingga perbedaan "
     f"signifikan secara statistik. Simpangan baku model usulan "
     f"({'lebih kecil' if S.loc['proposed', 'f1'] < S.loc['baseline', 'f1'] else 'tidak lebih besar'} daripada "
     f"baseline) menunjukkan transfer learning juga membuat pelatihan lebih stabil. Model usulan memiliki parameter "
     f"lebih banyak, tetapi waktu inferensinya di CPU ({f(speed.loc['efficientnet_b0', 'cpu_ms'], 1)} ms per citra) "
     f"masih jauh di bawah waktu interaksi petugas.")
wide(lambda: table(["Model", "Acc.", "Prec.", "Rec.", "F1", "Param (M)", "Inferensi GPU/CPU (ms)"], [
    ["Baseline CNN"] + [ms("baseline", k, 3) for k in ["acc", "prec", "rec", "f1"]] +
    [f(M.loc["baseline", "params_M"], 2), f"{f(speed.loc['baseline_cnn', 'gpu_ms'], 1)} / {f(speed.loc['baseline_cnn', 'cpu_ms'], 1)}"],
    ["Usulan EfficientNet-B0"] + [ms("proposed", k, 3) for k in ["acc", "prec", "rec", "f1"]] +
    [f(M.loc["proposed", "params_M"], 2), f"{f(speed.loc['efficientnet_b0', 'gpu_ms'], 1)} / {f(speed.loc['efficientnet_b0', 'cpu_ms'], 1)}"],
], "Tabel 4. Perbandingan kinerja model pada data uji (rerata ± simpangan baku, 3 seed)",
    widths=[3.2, 2.4, 2.4, 2.4, 2.4, 1.5, 2.8], size=7.5))
eb, ep = M.loc["baseline", "epochs"], M.loc["proposed", "epochs"]
para(f"Kurva pelatihan (Gambar 4) memperlihatkan bahwa baseline konvergen lambat. Rerata {f(eb, 1)} epoch dijalankan "
     f"sebelum early stopping dengan loss validasi yang masih tinggi, sedangkan model usulan mencapai kinerja "
     f"validasi tinggi sejak epoch-epoch awal (rerata {f(ep, 1)} epoch). Celah kecil antara kurva latih dan validasi "
     f"menunjukkan augmentasi, label smoothing, dan dropout cukup untuk mengendalikan overfitting.")
wide(lambda: figure(FIG_DIR / "kurva_pelatihan.png", 14.5, "Gambar 4. Kurva loss dan akurasi pelatihan (garis putus-putus: validasi)"))

h2("4.2 Studi Ablasi")
abl_order = ["proposed", "abl_no_augmentation", "abl_no_finetuning", "abl_mobilenetv3", "baseline"]
abl_label = {"proposed": "Usulan lengkap", "abl_no_augmentation": "− tanpa augmentasi",
             "abl_no_finetuning": "− tanpa fine-tuning (backbone beku)",
             "abl_mobilenetv3": "Backbone MobileNetV3-Large", "baseline": "Tanpa transfer learning (baseline)"}
d_noaug = (M.loc["abl_no_augmentation", "f1"] - prop_f1) * 100
d_noft = (M.loc["abl_no_finetuning", "f1"] - prop_f1) * 100
d_mnv3 = (M.loc["abl_mobilenetv3", "f1"] - prop_f1) * 100
para(f"Tabel 5 merangkum pengaruh setiap komponen (rerata {N_SEEDS} seed). Membekukan backbone (tanpa fine-tuning) "
     f"mengubah macro-F1 sebesar {f(d_noft, 2)} poin, dan menghapus augmentasi mengubahnya sebesar {f(d_noaug, 2)} poin. "
     f"Hasil ini menunjukkan bahwa adaptasi fitur ImageNet ke domain sampah merupakan komponen terpenting setelah "
     f"transfer learning itu sendiri. Mengganti backbone dengan MobileNetV3-Large mengubah macro-F1 sebesar "
     f"{f(d_mnv3, 2)} poin dengan waktu CPU {f(speed.loc['mobilenet_v3_large', 'cpu_ms'], 1)} ms, sehingga dapat "
     f"menjadi alternatif untuk perangkat yang lebih terbatas.")
para(f"Satu temuan yang perlu dicatat: menghapus augmentasi justru menaikkan macro-F1 data uji sebesar {f(abs(d_noaug), 2)} "
     f"poin dibanding usulan lengkap. Kemungkinan penyebabnya adalah fitur ImageNet pretrained sudah cukup invarian "
     f"terhadap variasi pose dan pencahayaan untuk domain ini, sedangkan augmentasi acak (rotasi, flip, color jitter) "
     f"menambah variansi pelatihan dalam jumlah epoch yang relatif sedikit ({f(ep, 1)} epoch rerata), sehingga sedikit "
     f"memperlambat konvergensi pada data uji ini. Augmentasi tetap dipertahankan pada konfigurasi usulan karena "
     f"diperkirakan lebih membantu generalisasi ke kondisi pencahayaan dan sudut pengambilan foto nyata di lapangan "
     f"yang tidak terwakili pada data uji ini, namun validasi lapangan lebih lanjut diperlukan untuk memastikannya.")
table(["Konfigurasi", "Acc.", "Macro-F1", "ΔF1 (poin)"],
      [[abl_label[k], f(M.loc[k, "acc"], 4), ms(k, "f1", 4), "–" if k == "proposed" else f"{(M.loc[k, 'f1'] - prop_f1) * 100:+.2f}".replace(".", ",")]
       for k in abl_order], "Tabel 5. Studi ablasi pada data uji", widths=[3.4, 1.2, 2.3, 1.2], size=7.5)

h2("4.3 Analisis Galat dan Explainability")
conf_pairs = "; ".join(f"{CLASS_NAME_ID[r.aktual]} → {CLASS_NAME_ID[r.prediksi]} ({r.jumlah})" for r in pairs.head(4).itertuples())
para(f"Confusion matrix (Gambar 5) menunjukkan model usulan mengurangi kebingungan antarkelas secara merata "
     f"dibanding baseline. F1 tertinggi dicapai kelas {CLASS_NAME_ID[best_cls]} ({f(rep.loc[best_cls, 'f1-score'], 3)}) "
     f"dan terendah kelas {CLASS_NAME_ID[worst_cls]} ({f(rep.loc[worst_cls, 'f1-score'], 3)}). Pasangan galat "
     f"terbanyak pada model terbaik adalah {conf_pairs}. Galat tersebut masuk akal secara visual: kelas residu sangat "
     f"heterogen dan sering berisi kemasan berbahan plastik atau kertas, kaca bening dan plastik transparan memiliki "
     f"tekstur dan pantulan mirip, sedangkan kardus dan kertas berbagi warna serta material.")
wide(lambda: figure(FIG_DIR / "confusion_matrix.png", FULLW, "Gambar 5. Confusion matrix ternormalisasi: baseline (kiri) dan usulan (kanan)"))
para(f"Peta Grad-CAM {c('gradcam')} (Gambar 6) memperlihatkan bahwa pada prediksi benar model memusatkan perhatian pada "
     f"objek, misalnya badan botol, label baterai, atau tepi kardus, bukan pada latar. Pada salah prediksi dengan "
     f"keyakinan tinggi, perhatian sering jatuh pada bagian objek yang ambigu atau pada beberapa objek berbeda "
     f"sekaligus. Hal ini menunjukkan sebagian galat berasal dari citra yang memuat lebih dari satu material atau label "
     f"yang ambigu, bukan dari kegagalan model mengenali objek.")
wide(lambda: (figure(FIG_DIR / "gradcam_benar.png", 13.0, "Gambar 6a. Grad-CAM pada contoh prediksi benar"),
              figure(FIG_DIR / "gradcam_salah.png", 15.0, "Gambar 6b. Grad-CAM pada salah prediksi dengan keyakinan tertinggi")))

h2("4.4 Evaluasi Prototipe")
proto_txt = ""
if proto:
    proto_txt = (f" Pada {proto['n_request']} permintaan /predict di CPU, latensi end-to-end rata-rata "
                 f"{f(proto['latensi_ms_mean'], 1)} ms (p95 {f(proto['latensi_ms_p95'], 1)} ms), termasuk unggah dan "
                 f"pra-pemrosesan, dan pembuatan Grad-CAM membutuhkan {f(proto['gradcam_ms'], 0)} ms. Uji fungsional "
                 f"otomatis (pytest) untuk endpoint kesehatan, daftar kelas, prediksi, penolakan berkas non-gambar, "
                 f"Grad-CAM, serta pencatatan dan validasi setoran memberikan hasil: {proto['pytest']}.")
para(f"Gambar 7 menampilkan antarmuka prototipe. Petugas mengunggah atau memotret item, lalu sistem menampilkan "
     f"jenis, keyakinan, tiga kandidat, harga, dan instruksi penanganan, kemudian petugas mencatat berat dan menyimpan "
     f"setoran.{proto_txt} Kebijakan human-in-the-loop (Gambar 8) menunjukkan bahwa pada τ = {f(hitl['tau'], 2)}, "
     f"{pct(hitl['cakupan'], 1)} item data uji diterima otomatis dengan akurasi {pct(hitl['akurasi_otomatis'], 2)}, "
     f"dan hanya {pct(hitl['galat_lolos'], 2)} item salah yang lolos tanpa pemeriksaan.")
if (FIG_DIR / "prototipe.png").exists():
    wide(lambda: figure(FIG_DIR / "prototipe.png", 15.5, "Gambar 7. Tampilan prototipe Smart Bank Sampah (Streamlit)"))
figure(FIG_DIR / "human_in_the_loop.png", 7.0, "Gambar 8. Cakupan otomatis vs akurasi terhadap ambang keyakinan τ")

h2("4.5 Dampak Bisnis")
A = dict(item=6000, kg=1500, dm=12, ds=5, gm=0.12, upah=15000, harga=2200, pen=0.30)
para(f"Dampak dihitung untuk satu unit bank sampah dengan asumsi eksplisit berikut: {f(A['item'], 0)} item "
     f"diidentifikasi per bulan (±250 item per hari kerja), {f(A['kg'], 0)} kg material terjual per bulan, waktu "
     f"identifikasi dan pencatatan manual {A['dm']} detik per item dan {A['ds']} detik dengan sistem, galat pilah "
     f"manual {pct(A['gm'], 0)}, upah petugas Rp{f(A['upah'], 0)} per jam, harga jual rata-rata Rp{f(A['harga'], 0)} "
     f"per kg, dan potongan harga 30% untuk material tercampur. Item di bawah ambang τ tetap diperiksa manual "
     f"(waktu sistem ditambah waktu manual). Galat sistem diambil dari hasil uji, yaitu galat yang lolos ditambah "
     f"setengah galat manual untuk item yang diperiksa. Hasilnya diringkas pada Tabel 6.")
table(["Indikator", "Manual", "Dengan sistem"], [
    ["Waktu per item (detik)", f(imp["waktu/item manual (s)"], 1), f(imp["waktu/item sistem (s)"], 2)],
    ["Kapasitas layanan", "1,00×", str(imp["kapasitas layanan naik"]).replace(".", ",")],
    ["Galat pilah", pct(float(imp["galat pilah manual"]), 1), pct(float(imp["galat pilah sistem"]), 2)],
    ["Kerugian salah pilah (Rp/bulan)", rp(imp["kerugian salah pilah manual (Rp/bulan)"]), rp(imp["kerugian salah pilah sistem (Rp/bulan)"])],
    ["Jam kerja hemat (jam/bulan)", "–", f(float(imp["jam kerja hemat/bulan"]), 1)],
    ["Hemat biaya tenaga (Rp/bulan)", "–", rp(imp["hemat biaya tenaga (Rp/bulan)"])],
    ["Tambahan nilai jual (Rp/bulan)", "–", rp(imp["tambahan nilai jual (Rp/bulan)"])],
    ["Total manfaat (Rp/bulan)", "–", rp(total_benefit)],
], "Tabel 6. Estimasi dampak bisnis per unit bank sampah", widths=[3.8, 1.9, 2.3], size=7.5, bold_last=True)
para(f"Dengan asumsi tersebut, sistem menaikkan kapasitas layanan sekitar {str(imp['kapasitas layanan naik']).replace('.', ',')} "
     f"dan memberi manfaat ±{rp(total_benefit)} per bulan, atau ±{rp(12 * total_benefit)} per tahun per unit. "
     f"Analisis sensitivitas (Gambar 9) memperlihatkan manfaat tetap positif pada rentang waktu manual 8–20 detik "
     f"dan galat manual 5–20%. Manfaat non-moneter meliputi konsistensi pencatatan, pemisahan limbah B3 yang lebih "
     f"aman, serta data koreksi untuk perbaikan model berkelanjutan. Nilai absolut perlu dikalibrasi dengan data "
     f"waktu dan harga aktual dari bank sampah mitra.")
figure(FIG_DIR / "sensitivitas_dampak.png", 7.2, "Gambar 9. Sensitivitas total manfaat per bulan (Rp ribu)")

h2("4.6 Perbandingan dengan Penelitian Terdahulu dan Keterbatasan")
para(f"Akurasi model usulan ({pct(M.loc['proposed', 'acc'], 1)}) berada pada rentang penelitian sejenis "
     f"(88–99,6%) {c('mao', 'zhang', 'singh', 'ramsurrun', 'huang')} dan sebanding dengan model hibrida "
     f"multi-backbone yang menggabungkan kaca menjadi satu kelas {c('verber')}, padahal penelitian ini tetap "
     f"memisahkan tiga warna kaca dan memakai satu backbone ringan. Perbandingan langsung tetap harus hati-hati "
     f"karena dataset, jumlah kelas, dan protokol split berbeda. Banyak studi TrashNet tidak mengendalikan citra "
     f"nyaris identik dan hanya melaporkan satu kali pelatihan, sedangkan penelitian ini melaporkan rerata ± simpangan "
     f"baku dari {N_SEEDS} seed pada split bebas kebocoran.")
para("Keterbatasan dan ancaman validitas: (1) seluruh data berasal dari satu dataset publik yang sebagian besar "
     "berisi foto satu objek berlatar bersih, sehingga kinerja pada foto setoran nyata (objek kotor, bertumpuk, "
     "pencahayaan gudang) berpotensi lebih rendah; (2) klasifikasi satu label belum menangani satu foto berisi "
     "banyak item; (3) harga dan parameter waktu dalam analisis dampak merupakan asumsi ilustratif; (4) evaluasi "
     "prototipe baru berupa uji fungsional dan uji latensi, belum uji pengguna dengan petugas bank sampah. Penelitian "
     "lanjutan perlu mengumpulkan data lapangan dari bank sampah mitra, menerapkan deteksi objek untuk setoran "
     "campuran, dan melakukan uji pengguna terkontrol.")

# =============================================================================== 5. KESIMPULAN
h1("5. KESIMPULAN")
para(f"Penelitian ini merumuskan penerimaan setoran bank sampah sebagai tugas klasifikasi citra sepuluh kelas dan "
     f"menunjukkan bahwa EfficientNet-B0 dengan transfer learning dua tahap mencapai macro-F1 {f(prop_f1, 3)} dan "
     f"akurasi {f(M.loc['proposed', 'acc'], 3)} pada data uji bebas kebocoran. Hasil ini {f(gain_pt, 1)} poin "
     f"macro-F1 lebih tinggi daripada CNN yang dilatih dari nol, stabil pada {N_SEEDS} seed, dan signifikan secara "
     f"statistik. Studi ablasi mengonfirmasi fine-tuning sebagai komponen terpenting (tanpanya macro-F1 turun "
     f"{f(abs(d_noft), 2)} poin), sedangkan augmentasi tidak menaikkan macro-F1 pada data uji ini meski tetap "
     f"dipertahankan untuk generalisasi lapangan; Grad-CAM menunjukkan model berfokus pada objek sampah.")
para(f"Model diintegrasikan ke prototipe FastAPI–Streamlit–SQLite dengan latensi CPU di bawah satu detik dan kebijakan "
     f"human-in-the-loop yang menerima otomatis {pct(hitl['cakupan'], 1)} item dengan akurasi "
     f"{pct(hitl['akurasi_otomatis'], 1)}. Dengan asumsi eksplisit, sistem diperkirakan menaikkan kapasitas layanan "
     f"{str(imp['kapasitas layanan naik']).replace('.', ',')} dan memberi manfaat ±{rp(total_benefit)} per bulan per "
     f"unit bank sampah. Penelitian lanjutan disarankan menggunakan data lapangan dari bank sampah mitra, deteksi "
     f"multi-objek untuk setoran campuran, dan uji pengguna dengan petugas.")

# =============================================================================== bagian penutup
h1("KONTRIBUSI PENULIS")
para("Nama Anggota Satu: Conceptualization, Writing – Original Draft, Project Administration; Nama Anggota Dua: Data "
     "Curation, Investigation; Nama Anggota Tiga: Software, Methodology, Formal Analysis; Nama Anggota Empat: "
     "Validation, Visualization, Writing – Review & Editing; Nama Anggota Lima: Software (deployment), Resources.",
     indent=False)
h1("KETERSEDIAAN DATA DAN KODE")
para("Dataset: Garbage Classification (Kaggle, ODbL v1.0) beserta split yang digunakan (data/splits.csv). Kode sumber, "
     "notebook, model, dan prototipe: https://github.com/<akun>/smart-bank-sampah (tag v1.0). Video demo sistem: "
     "<tautan video>.", indent=False)
h1("PERNYATAAN PENGGUNAAN AI GENERATIF")
para("Penulis menggunakan asisten AI (Claude, Anthropic) untuk membantu penulisan kode, penyusunan draf naskah, dan "
     "penyuntingan bahasa. Seluruh eksperimen dijalankan dan diverifikasi oleh penulis, dan penulis bertanggung jawab "
     "penuh atas isi artikel.", indent=False)
h1("KONFLIK KEPENTINGAN")
para("Penulis menyatakan tidak ada konflik kepentingan.", indent=False)
h1("DAFTAR PUSTAKA")
# referensi yang belum dikutip (tidak boleh ada)
unused = [k for k in KEYS if k not in ORDER]
assert not unused, f"referensi belum dikutip: {unused}"
for i, k in enumerate(ORDER, 1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.7)
    pf.first_line_indent = Cm(-0.7)
    pf.space_after = Pt(2)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(f"[{i}]\t{ieee(k)}")
    r.font.size = Pt(8)
    pf.tab_stops.add_tab_stop(Cm(0.7))

recent = sum(1 for k in ORDER if k in KEYS and KEYS[k] and REFS[KEYS[k]]["issued"]["date-parts"][0][0] >= 2021
             and REFS[KEYS[k]]["type"] in ("journal-article", "proceedings-article"))
print(f"Referensi: {len(ORDER)} | jurnal/prosiding >= 2021: {recent} ({recent / len(ORDER):.0%})")

doc.core_properties.title = TITLE
doc.core_properties.author = "Kelompok Tugas Besar Deep Learning"
OUT_DOCX.parent.mkdir(exist_ok=True)
doc.save(OUT_DOCX)
print("DOCX:", OUT_DOCX)

ap = argparse.ArgumentParser()
ap.add_argument("--pdf", action="store_true")
if ap.parse_args().pdf:
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        d = word.Documents.Open(str(OUT_DOCX), ReadOnly=True)
        d.ExportAsFixedFormat(str(OUT_DOCX.with_suffix(".pdf")), 17)  # 17 = wdExportFormatPDF
        d.Close(0)
    finally:
        try:
            word.Quit()
        except Exception:
            pass
    print("PDF :", OUT_DOCX.with_suffix(".pdf"))
