"""Jalankan notebook dari awal sampai akhir dan simpan keluarannya.

    python scripts/run_notebook.py                    # eksekusi penuh (melatih semua eksperimen)
    SBS_QUICK=1 python scripts/run_notebook.py        # uji cepat (1 epoch, 1 seed) -> _quick/
"""
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "notebooks" / "Smart_Bank_Sampah.ipynb"
quick = os.environ.get("SBS_QUICK") == "1"
dst = ROOT / "_quick" / "Smart_Bank_Sampah_quick.ipynb" if quick else src
nb = nbformat.read(src, as_version=4)
client = NotebookClient(nb, timeout=None, kernel_name="python3",
                        resources={"metadata": {"path": str(ROOT / "notebooks")}})
try:
    client.execute()
finally:
    dst.parent.mkdir(exist_ok=True)
    nbformat.write(nb, dst)
    print("Notebook tersimpan:", dst, file=sys.stderr)
