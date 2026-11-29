"""Evaluasi prototipe: uji fungsional (pytest) + waktu respons API end-to-end.

    python scripts/eval_prototype.py      -> reports/results/uji_prototipe.json
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SBS_DEVICE", "cpu")  # skenario deployment: komputer bank sampah tanpa GPU

from fastapi.testclient import TestClient  # noqa: E402

import app.api as api  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402

N = 100
out = {}

# 1) uji fungsional
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, capture_output=True, text=True)
last = [l for l in r.stdout.strip().splitlines() if l.strip()][-1]
out["pytest"] = last
print("pytest:", last)

# 2) waktu respons end-to-end lewat HTTP (TestClient), CPU
api.DB_PATH = ROOT / "_quick_eval.db"
client = TestClient(api.app)
df = pd.read_csv(ROOT / "data" / "splits.csv")
sample = df[df.split == "test"].sample(N, random_state=7)
lat, inf, correct = [], [], 0
for _, row in sample.iterrows():
    data = (ROOT / "data" / row.path).read_bytes()
    t = time.perf_counter()
    j = client.post("/predict", files={"file": ("x.jpg", data)}).json()
    lat.append((time.perf_counter() - t) * 1000)
    inf.append(j["waktu_inferensi_ms"])
    correct += j["prediksi"] == row.label
lat, inf = np.array(lat[5:]), np.array(inf[5:])  # buang 5 warm-up
out["device"] = str(api.predictor.device)
out["n_request"] = int(len(lat))
out["latensi_ms_mean"] = float(lat.mean())
out["latensi_ms_p50"] = float(np.percentile(lat, 50))
out["latensi_ms_p95"] = float(np.percentile(lat, 95))
out["inferensi_ms_mean"] = float(inf.mean())
out["akurasi_sampel_api"] = correct / N

t = time.perf_counter()
client.post("/explain", files={"file": ("x.jpg", data)})
out["gradcam_ms"] = (time.perf_counter() - t) * 1000
api.DB_PATH.unlink(missing_ok=True)

(RESULTS_DIR / "uji_prototipe.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
