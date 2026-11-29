"""Gambar diagram laporan: alur penelitian (Gambar 1), arsitektur model (Gambar 2), arsitektur sistem (Gambar 3)."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

C = {"data": "#DCEBFA", "model": "#E3F4E1", "eval": "#FFF1D6", "sys": "#F3E3F7", "grey": "#EEEEEE"}


def box(ax, x, y, w, h, text, color, fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, p, q, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=0.9, color="#333333", ls=ls))


def alur():
    fig, ax = plt.subplots(figsize=(3.5, 5.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 16.4); ax.axis("off")
    steps = [
        ("Akuisisi data\nGarbage Classification (12 kelas) → 10 kelas", C["data"]),
        ("Pembersihan & deduplikasi\nMD5 + near-duplicate dHash (Hamming ≤ 4)", C["data"]),
        ("Split stratified-group 70/15/15\n(train 5.848 · val 1.182 · uji 1.165)", C["data"]),
        ("Pra-pemrosesan & augmentasi\nresize 256 → crop 224, augmentasi GPU", C["data"]),
        ("Pelatihan 3 seed\nBaseline CNN  vs  EfficientNet-B0 (TL + FT)", C["model"]),
        ("Studi ablasi\n−augmentasi · −fine-tuning · MobileNetV3", C["model"]),
        ("Evaluasi data uji\nAcc · P · R · macro-F1 · McNemar · Grad-CAM", C["eval"]),
        ("Kebijakan human-in-the-loop\nambang keyakinan τ (validasi)", C["eval"]),
        ("Deployment prototipe\nFastAPI + Streamlit + SQLite (Docker)", C["sys"]),
        ("Analisis dampak bisnis\nwaktu layanan · nilai jual · sensitivitas", C["sys"]),
    ]
    h, gap, y = 1.25, 0.37, 16.2
    for i, (t, c) in enumerate(steps):
        y -= h
        box(ax, 0.3, y, 9.4, h, t, c, fs=6.6)
        if i < len(steps) - 1:
            arrow(ax, (5, y), (5, y - gap))
        y -= gap
    plt.savefig(OUT / "gambar1_alur_penelitian.png", dpi=300, bbox_inches="tight")
    plt.close()


def arsitektur():
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.set_xlim(0, 27.6); ax.set_ylim(0, 10); ax.axis("off")
    ax.text(0.2, 9.5, "(a) Model usulan: EfficientNet-B0 + transfer learning dua tahap", fontsize=8, fontweight="bold")
    blocks = [("Input\n224²×3", C["grey"], 2.6),
              ("Stem\nConv3×3\n32", C["model"], 2.6),
              ("MBConv1\n×1, 16", C["model"], 2.4),
              ("MBConv6\n×2, 24", C["model"], 2.4),
              ("MBConv6\n×2, 40", C["model"], 2.4),
              ("MBConv6\n×3, 80", C["model"], 2.4),
              ("MBConv6\n×3, 112", C["model"], 2.4),
              ("MBConv6\n×4, 192", C["model"], 2.4),
              ("MBConv6\n×1, 320", C["model"], 2.4),
              ("Conv1×1\n1280\n(Grad-CAM)", C["model"], 2.6),
              ("GAP +\nDropout 0,3\n+ FC-10", C["eval"], 2.6)]
    x = 0.2
    for i, (t, c, w) in enumerate(blocks):
        box(ax, x, 5.0, w - 0.35, 3.3, t, c, fs=5.3)
        if i < len(blocks) - 1:
            arrow(ax, (x + w - 0.35, 6.65), (x + w, 6.65))
        x += w
    ax.add_patch(FancyBboxPatch((2.65, 4.6), 21.95, 4.1, boxstyle="round,pad=0.02", fc="none", ec="#2E7D32", ls="--", lw=0.9))
    ax.text(12.8, 4.0, "Backbone pretrained ImageNet-1K (±4,0 M param.) — beku 2 epoch, lalu fine-tuning (LR 1e-4)",
            ha="center", fontsize=6.4, color="#2E7D32")
    ax.text(25.95, 3.75, "kepala baru\n(LR 1e-3)", ha="center", fontsize=6.4, color="#B26A00")
    ax.text(0.2, 2.7, "(b) Baseline: CNN dari nol", fontsize=8, fontweight="bold")
    bl = ["Input\n224²×3", "(Conv-BN-ReLU)×2\n32 + MaxPool", "(Conv-BN-ReLU)×2\n64 + MaxPool",
          "(Conv-BN-ReLU)×2\n128 + MaxPool", "(Conv-BN-ReLU)×2\n256 + MaxPool", "GAP + Dropout\n0,3 + FC-10"]
    x, w = 0.2, 4.55
    for i, t in enumerate(bl):
        box(ax, x, 0.1, w - 0.4, 2.0, t, C["grey"] if i == 0 else (C["eval"] if i == len(bl) - 1 else C["data"]), fs=5.3)
        if i < len(bl) - 1:
            arrow(ax, (x + w - 0.4, 1.1), (x + w, 1.1))
        x += w
    plt.savefig(OUT / "gambar2_arsitektur_model.png", dpi=300, bbox_inches="tight")
    plt.close()


def sistem():
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    box(ax, 0.2, 7.6, 3.6, 2.0, "Petugas\nbank sampah\n(kamera/unggah)", C["grey"], fs=6.8)
    box(ax, 5.2, 7.6, 4.6, 2.0, "Antarmuka Streamlit\nprediksi · Grad-CAM ·\nkoreksi · catat setoran", C["sys"], fs=6.5)
    box(ax, 5.2, 3.9, 4.6, 2.5, "REST API FastAPI\n/predict  /explain\n/setoran  /kelas  /health", C["eval"], fs=6.5)
    box(ax, 0.2, 3.9, 3.8, 2.5, "Model serving\nEfficientNet-B0\n(PyTorch, CPU/GPU)\nτ cek manual", C["model"], fs=6.5)
    box(ax, 5.2, 0.3, 4.6, 2.3, "SQLite\ntransaksi setoran\n+ jejak koreksi", C["data"], fs=6.5)
    box(ax, 0.2, 0.3, 3.8, 2.3, "harga_sampah.json\nharga & penanganan\nper kelas", C["data"], fs=6.5)
    arrow(ax, (3.8, 8.6), (5.2, 8.6), "<|-|>")
    arrow(ax, (7.5, 7.6), (7.5, 6.4), "<|-|>")
    arrow(ax, (5.2, 5.15), (4.0, 5.15), "<|-|>")
    arrow(ax, (7.5, 3.9), (7.5, 2.6), "<|-|>")
    arrow(ax, (5.2, 4.3), (4.0, 1.9), "<|-")
    ax.text(4.5, 9.1, "HTTP", ha="center", fontsize=6)
    ax.text(7.7, 7.0, "JSON", fontsize=6)
    ax.add_patch(FancyBboxPatch((0.05, 0.1), 9.9, 6.55, boxstyle="round,pad=0.02", fc="none", ec="#7B1FA2", ls="--", lw=0.8))
    ax.text(0.2, 6.75, "Container Docker (server lokal bank sampah)", fontsize=6, color="#7B1FA2")
    plt.savefig(OUT / "gambar3_arsitektur_sistem.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    alur(); arsitektur(); sistem()
    print("Diagram tersimpan di", OUT)
