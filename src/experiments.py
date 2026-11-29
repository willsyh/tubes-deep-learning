"""Daftar eksperimen: baseline, model usulan, dan studi ablasi.

Semua eksperimen memakai protokol yang sama: split train/val/test identik,
fungsi loss CrossEntropy + label smoothing 0,1, optimizer AdamW, cosine LR schedule,
early stopping pada macro-F1 validasi, dan evaluasi pada data uji yang sama.
"""
import os
from dataclasses import replace

from .config import SEEDS
from .engine import ExpConfig

QUICK = os.environ.get("SBS_QUICK") == "1"  # mode uji cepat (1 epoch, 1 seed)

BASELINE = ExpConfig(name="baseline", model="baseline_cnn", epochs=30, lr=1e-3, patience=6)
PROPOSED = ExpConfig(name="proposed", model="efficientnet_b0", epochs=15, warmup_epochs=2,
                     lr=1e-3, lr_backbone=1e-4, patience=4)

EXPERIMENTS = {
    "baseline": BASELINE,
    "proposed": PROPOSED,
    # --- studi ablasi terhadap model usulan ---
    "abl_no_augmentation": replace(PROPOSED, name="abl_no_augmentation", augment=False),
    "abl_no_finetuning": replace(PROPOSED, name="abl_no_finetuning", freeze_backbone=True, warmup_epochs=0),
    "abl_mobilenetv3": replace(PROPOSED, name="abl_mobilenetv3", model="mobilenet_v3_large"),
}

RUN_SEEDS = SEEDS[:1] if QUICK else SEEDS


def get_config(key: str, seed: int) -> ExpConfig:
    cfg = replace(EXPERIMENTS[key], seed=seed)
    if QUICK:
        cfg = replace(cfg, epochs=1, warmup_epochs=0 if cfg.freeze_backbone else min(cfg.warmup_epochs, 0))
    return cfg
