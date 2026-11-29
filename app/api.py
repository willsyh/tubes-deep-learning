"""REST API Smart Bank Sampah (FastAPI).

Jalankan dari root repo:
    uvicorn app.api:app --host 0.0.0.0 --port 8000
Dokumentasi interaktif: http://localhost:8000/docs
"""
import base64
import io
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import CLASS_NAME_ID, CLASSES  # noqa: E402
from src.inference import WastePredictor, load_prices  # noqa: E402

DB_PATH = ROOT / "app" / "bank_sampah.db"
app = FastAPI(title="Smart Bank Sampah API", version="1.0",
              description="Klasifikasi citra sampah daur ulang + pencatatan setoran nasabah.")
predictor = WastePredictor(device=os.environ.get("SBS_DEVICE"))  # mis. SBS_DEVICE=cpu


def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS setoran (
        id INTEGER PRIMARY KEY AUTOINCREMENT, waktu TEXT, nasabah TEXT, kelas TEXT,
        prediksi_model TEXT, confidence REAL, dikoreksi INTEGER, berat_kg REAL,
        harga_per_kg REAL, nilai_rp REAL)""")
    return con


def read_image(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Berkas bukan gambar yang valid")


@app.get("/health")
def health():
    return {"status": "ok", "model": predictor.arch, "device": str(predictor.device),
            "test_f1": predictor.meta.get("test_f1")}


@app.get("/kelas")
def kelas():
    prices = load_prices()
    return [{"kelas": c, "nama": CLASS_NAME_ID[c], **prices[c]} for c in CLASSES]


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 3):
    return predictor.predict(read_image(await file.read()), top_k=top_k)


@app.post("/explain")
async def explain(file: UploadFile = File(...)):
    """Kembalikan overlay Grad-CAM (PNG base64) untuk kelas prediksi."""
    ov = predictor.explain(read_image(await file.read()))
    buf = io.BytesIO()
    Image.fromarray(ov).save(buf, format="PNG")
    return {"gradcam_png_base64": base64.b64encode(buf.getvalue()).decode()}


class Setoran(BaseModel):
    nasabah: str = Field(..., min_length=1, max_length=100)
    kelas: str
    prediksi_model: str
    confidence: float = Field(..., ge=0, le=1)
    berat_kg: float = Field(..., gt=0, le=1000)


@app.post("/setoran")
def simpan_setoran(s: Setoran):
    if s.kelas not in CLASSES or s.prediksi_model not in CLASSES:
        raise HTTPException(status_code=400, detail="Kelas tidak dikenal")
    harga = load_prices()[s.kelas]["harga_per_kg"]
    nilai = round(harga * s.berat_kg, 2)
    with db() as con:
        cur = con.execute(
            "INSERT INTO setoran (waktu, nasabah, kelas, prediksi_model, confidence, dikoreksi, berat_kg, "
            "harga_per_kg, nilai_rp) VALUES (?,?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), s.nasabah, s.kelas, s.prediksi_model,
             s.confidence, int(s.kelas != s.prediksi_model), s.berat_kg, harga, nilai))
    return {"id": cur.lastrowid, "nilai_rp": nilai, "harga_per_kg": harga}


@app.get("/setoran")
def daftar_setoran(limit: int = 50):
    with db() as con:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM setoran ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
