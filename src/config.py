"""Konfigurasi global proyek Smart Bank Sampah."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLITS_CSV = DATA_DIR / "splits.csv"
# SBS_QUICK=1 -> uji cepat; keluaran dipisah agar tidak menimpa hasil eksperimen utama
_OUT = ROOT / "_quick" if os.environ.get("SBS_QUICK") == "1" else ROOT
MODELS_DIR = _OUT / "models"
RESULTS_DIR = _OUT / "reports" / "results"
FIG_DIR = _OUT / "reports" / "figures"
for _d in (MODELS_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "battery", "biological", "brown-glass", "cardboard", "green-glass",
    "metal", "paper", "plastic", "trash", "white-glass",
]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

# Nama tampilan Bahasa Indonesia untuk prototipe/laporan
CLASS_NAME_ID = {
    "battery": "Baterai (B3)",
    "biological": "Organik",
    "brown-glass": "Kaca cokelat",
    "cardboard": "Kardus",
    "green-glass": "Kaca hijau",
    "metal": "Logam",
    "paper": "Kertas",
    "plastic": "Plastik",
    "trash": "Residu",
    "white-glass": "Kaca bening",
}

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SEEDS = [42, 123, 2024]
