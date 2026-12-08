"""Stores the scan and its heat-map next to each prediction."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .imaging import overlay_heatmap, to_data_url, to_png_bytes


def _relative_dir(prediction_id: str) -> Path:
    return Path(date.today().isoformat()) / prediction_id


def write_prediction_artifacts(
    prediction_id: str, gray_display: Image.Image, heatmap: np.ndarray | None
) -> dict[str, object]:
    relative = _relative_dir(prediction_id)
    target = config.UPLOAD_DIR / relative
    target.mkdir(parents=True, exist_ok=True)

    scan = gray_display.convert("RGB")
    (target / "scan.png").write_bytes(to_png_bytes(scan))

    result: dict[str, object] = {
        "image_path": str(relative / "scan.png"),
        "scan_preview": to_data_url(scan),
        "heatmap_path": None,
        "heatmap_url": None,
        "heatmap_preview": None,
    }
    if heatmap is not None:
        overlay = overlay_heatmap(scan, heatmap)
        (target / "heatmap.png").write_bytes(to_png_bytes(overlay))
        result["heatmap_path"] = str(relative / "heatmap.png")
        result["heatmap_url"] = f"/files/{result['heatmap_path']}"
        result["heatmap_preview"] = to_data_url(overlay)
    result["image_url"] = f"/files/{result['image_path']}"
    if result["heatmap_preview"] is None:
        result["heatmap_preview"] = result["scan_preview"]
        result["heatmap_url"] = result["image_url"]
    return result


def absolute_path(relative: str) -> Path:
    return config.UPLOAD_DIR / relative
