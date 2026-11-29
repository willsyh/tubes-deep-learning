"""Predictor untuk prototipe (FastAPI & Streamlit)."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import CLASS_NAME_ID, CLASSES, IMG_SIZE, MODELS_DIR, ROOT
from .data import center_crop, preprocess_pil, square_resize
from .gradcam import GradCAM, overlay
from .models import build_model, gradcam_layer

DEPLOY_DIR = MODELS_DIR / "deploy"
PRICE_FILE = ROOT / "app" / "harga_sampah.json"


def load_prices() -> dict:
    with open(PRICE_FILE, encoding="utf8") as f:
        return json.load(f)


class WastePredictor:
    def __init__(self, weights: Path | None = None, device: str | None = None):
        meta_path = DEPLOY_DIR / "model_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"arch": "efficientnet_b0"}
        self.arch = meta["arch"]
        self.meta = meta
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_model(self.arch)
        w = weights or DEPLOY_DIR / "model.pt"
        self.model.load_state_dict(torch.load(w, map_location="cpu"))
        self.model.to(self.device).eval()
        self.prices = load_prices()
        self.low_conf = meta.get("low_confidence_threshold", 0.6)

    @torch.no_grad()
    def predict(self, img: Image.Image, top_k: int = 3) -> dict:
        t0 = time.perf_counter()
        x = preprocess_pil(img).to(self.device)
        prob = self.model(x).softmax(1)[0].cpu().numpy()
        ms = (time.perf_counter() - t0) * 1000
        order = np.argsort(-prob)[:top_k]
        top = [{"kelas": CLASSES[i], "nama": CLASS_NAME_ID[CLASSES[i]], "prob": float(prob[i])} for i in order]
        best = CLASSES[order[0]]
        info = self.prices.get(best, {})
        return {
            "prediksi": best,
            "nama": CLASS_NAME_ID[best],
            "confidence": float(prob[order[0]]),
            "perlu_cek_manual": bool(prob[order[0]] < self.low_conf),
            "top_k": top,
            "harga_per_kg": info.get("harga_per_kg"),
            "kategori": info.get("kategori"),
            "penanganan": info.get("penanganan"),
            "waktu_inferensi_ms": round(ms, 1),
        }

    def explain(self, img: Image.Image) -> np.ndarray:
        """Overlay Grad-CAM (224x224 RGB uint8) untuk kelas prediksi."""
        cam_engine = GradCAM(self.model, gradcam_layer(self.model))
        try:
            x = preprocess_pil(img).to(self.device)
            cam, _, _ = cam_engine(x)
        finally:
            cam_engine.remove()
        rgb = np.array(square_resize(img))
        rgb = center_crop(torch.from_numpy(rgb).permute(2, 0, 1), IMG_SIZE).permute(1, 2, 0).numpy()
        return overlay(rgb, cam)
