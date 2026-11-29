"""Uji fungsional REST API prototipe.  Jalankan: pytest -q"""
import io
import os
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("fastapi")
os.environ.setdefault("SBS_DEVICE", "cpu")
from src.config import MODELS_DIR  # noqa: E402

if not (MODELS_DIR / "deploy" / "model.pt").exists():
    pytest.skip("model deploy belum diekspor (jalankan notebook)", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

import app.api as api  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    api.DB_PATH = tmp_path_factory.mktemp("db") / "test.db"  # jangan sentuh DB asli
    return TestClient(api.app)


def sample(label):
    df = pd.read_csv(ROOT / "data" / "splits.csv")
    row = df[(df.split == "test") & (df.label == label)].iloc[0]
    return (ROOT / "data" / row.path).read_bytes()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_kelas_lengkap(client):
    assert len(client.get("/kelas").json()) == 10


@pytest.mark.parametrize("label", ["cardboard", "battery", "green-glass"])
def test_predict_struktur(client, label):
    r = client.post("/predict", files={"file": ("x.jpg", sample(label))})
    assert r.status_code == 200
    j = r.json()
    assert j["prediksi"] in api.CLASSES
    assert 0 <= j["confidence"] <= 1
    assert len(j["top_k"]) == 3
    probs = [t["prob"] for t in j["top_k"]]
    assert probs == sorted(probs, reverse=True) and sum(probs) <= 1 + 1e-6
    assert j["top_k"][0]["kelas"] == j["prediksi"]


def test_predict_bukan_gambar(client):
    r = client.post("/predict", files={"file": ("x.txt", b"bukan gambar")})
    assert r.status_code == 400


def test_explain(client):
    buf = io.BytesIO()
    Image.new("RGB", (300, 260), (120, 80, 40)).save(buf, format="JPEG")
    r = client.post("/explain", files={"file": ("x.jpg", buf.getvalue())})
    assert r.status_code == 200 and len(r.json()["gradcam_png_base64"]) > 100


def test_setoran_alur(client):
    r = client.post("/setoran", json={"nasabah": "N-001", "kelas": "plastic", "prediksi_model": "plastic",
                                       "confidence": 0.97, "berat_kg": 2.5})
    assert r.status_code == 200
    assert r.json()["nilai_rp"] == pytest.approx(2.5 * r.json()["harga_per_kg"])
    rows = client.get("/setoran").json()
    assert rows[0]["nasabah"] == "N-001" and rows[0]["dikoreksi"] == 0


def test_setoran_validasi(client):
    r = client.post("/setoran", json={"nasabah": "N-002", "kelas": "emas", "prediksi_model": "plastic",
                                       "confidence": 0.5, "berat_kg": 1})
    assert r.status_code == 400
    r = client.post("/setoran", json={"nasabah": "N-002", "kelas": "plastic", "prediksi_model": "plastic",
                                       "confidence": 0.5, "berat_kg": -1})
    assert r.status_code == 422
