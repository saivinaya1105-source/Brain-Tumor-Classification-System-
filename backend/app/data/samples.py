"""Synthetic demo slices so the app is usable before the real Figshare dataset is added.

These are drawn from scratch (skull ring, textured parenchyma, ventricles, and a
class-typical lesion) and are clearly named "synthetic" in the UI. They exercise the whole
upload -> classify -> heat-map path; they are not patient data.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from .. import config

SIZE = 256


def _grid() -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    return xs - SIZE / 2, ys - SIZE / 2


def _ellipse(dx: np.ndarray, dy: np.ndarray, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    return (((dx - cx) / rx) ** 2 + ((dy - cy) / ry) ** 2) <= 1.0


def _blob(dx: np.ndarray, dy: np.ndarray, cx: float, cy: float, rx: float, ry: float, softness: float = 0.35) -> np.ndarray:
    distance = np.sqrt(((dx - cx) / rx) ** 2 + ((dy - cy) / ry) ** 2)
    return np.clip((1.0 - distance) / softness, 0.0, 1.0)


def build_slice(kind: str, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    dx, dy = _grid()

    skull = _ellipse(dx, dy, 0, 0, 118, 132) & ~_ellipse(dx, dy, 0, 4, 104, 118)
    brain = _ellipse(dx, dy, 0, 4, 104, 118)
    image = np.zeros((SIZE, SIZE), dtype=np.float32)
    image[skull] = 0.88
    texture = rng.normal(0.0, 0.05, size=(SIZE, SIZE))
    image[brain] = 0.46 + texture[brain]

    # Sulci: low-frequency speckle inside the parenchyma.
    speckle = rng.normal(0.0, 0.035, size=(SIZE, SIZE))
    image[brain] += speckle[brain]

    # Ventricles.
    image[_ellipse(dx, dy, -16, -6, 9, 26)] = 0.16
    image[_ellipse(dx, dy, 16, -6, 9, 26)] = 0.16
    image[_ellipse(dx, dy, 0, 40, 7, 12)] = 0.18

    if kind == "meningioma":
        lesion = _blob(dx, dy, 74, -52, 30, 24, softness=0.30)
        image = np.clip(image + lesion * 0.55, 0, 1)
    elif kind == "glioma":
        lesion = (
            _blob(dx, dy, -34, 18, 40, 34, softness=0.75)
            + _blob(dx, dy, -8, 44, 26, 22, softness=0.8)
            + _blob(dx, dy, -52, -6, 20, 18, softness=0.85)
        )
        lesion = np.clip(lesion, 0, 1)
        image = np.clip(image * (1 - lesion * 0.4) + lesion * 0.62, 0, 1)
    elif kind == "pituitary":
        lesion = _blob(dx, dy, 2, 74, 17, 15, softness=0.35)
        image = np.clip(image + lesion * 0.5, 0, 1)
    elif kind != "none":
        raise ValueError(f"Unknown synthetic slice type: {kind}")

    array = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    out = Image.fromarray(array, mode="L").filter(ImageFilter.GaussianBlur(0.8))
    return out


SPECIMENS = [
    ("meningioma_peripheral.png", "meningioma", 11),
    ("meningioma_upper_right.png", "meningioma", 27),
    ("glioma_left_lobe.png", "glioma", 5),
    ("glioma_large_infiltrative.png", "glioma", 42),
    ("pituitary_sellar.png", "pituitary", 8),
    ("pituitary_sellar_small.png", "pituitary", 19),
    ("none_clean_slice.png", "none", 3),
]


def ensure_samples() -> list[str]:
    config.ensure_dirs()
    created = []
    for filename, kind, seed in SPECIMENS:
        target = config.SAMPLE_DIR / filename
        if not target.exists():
            build_slice(kind, seed).save(target, format="PNG")
            created.append(filename)
    return created
