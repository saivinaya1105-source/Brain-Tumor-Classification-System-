"""Runtime configuration for the brain tumour classification API."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent

DATA_DIR = Path(os.getenv("BRAIN_TUMOR_DATA_DIR", BACKEND_ROOT / "data"))
UPLOAD_DIR = Path(os.getenv("BRAIN_TUMOR_UPLOAD_DIR", DATA_DIR / "uploads"))
CHECKPOINT_DIR = Path(os.getenv("BRAIN_TUMOR_CHECKPOINT_DIR", BACKEND_ROOT / "checkpoints"))
SAMPLE_DIR = Path(os.getenv("BRAIN_TUMOR_SAMPLE_DIR", DATA_DIR / "samples"))
DATABASE_PATH = Path(os.getenv("BRAIN_TUMOR_DB", DATA_DIR / "app.db"))
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

MAX_UPLOAD_BYTES = int(os.getenv("BRAIN_TUMOR_MAX_UPLOAD_BYTES", 12 * 1024 * 1024))

# auto -> use the trained CNN when a checkpoint is present, demo predictor otherwise.
PREDICTOR = os.getenv("BRAIN_TUMOR_PREDICTOR", "auto").lower()

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "BRAIN_TUMOR_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
    ).split(",")
    if origin.strip()
]

CLASS_NAMES = ["glioma", "meningioma", "pituitary"]

DISCLAIMER = (
    "Demonstration tool for an academic project report. Not a medical device and not a "
    "substitute for a radiologist's diagnosis."
)


def ensure_dirs() -> None:
    for path in (DATA_DIR, UPLOAD_DIR, CHECKPOINT_DIR, SAMPLE_DIR):
        path.mkdir(parents=True, exist_ok=True)
