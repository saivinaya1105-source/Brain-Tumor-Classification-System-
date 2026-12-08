"""Image loading, normalisation and heat-map helpers (numpy + Pillow only)."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageOps

ALLOWED_FORMATS = {"PNG", "JPEG", "BMP", "WEBP", "TIFF"}


def open_upload(payload: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(payload))
    except Exception as exc:  # PIL raises several unrelated error types
        raise ValueError("Could not decode the file as an image.") from exc
    if image.format not in ALLOWED_FORMATS:
        raise ValueError(f"Unsupported image format: {image.format!r}.")
    return ImageOps.exif_transpose(image)


def to_gray(image: Image.Image) -> Image.Image:
    if image.mode in ("L", "LA"):
        return image.convert("L")
    return image.convert("RGB").convert("L")


def resize(image: Image.Image, size: int) -> Image.Image:
    return image.resize((size, size), Image.BILINEAR)


def normalize(gray: Image.Image) -> np.ndarray:
    """Scale a grayscale image into float32 [0, 1] using its own intensity range."""
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian smoothing with reflect padding."""
    radius = max(1, int(round(sigma * 3)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1, dtype=np.float64) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(arr, ((0, 0), (radius, radius)), mode="reflect")
    rows = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), 1, padded)
    padded = np.pad(rows, ((radius, radius), (0, 0)), mode="reflect")
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), 0, padded).astype(
        np.float32
    )


def otsu_threshold(arr: np.ndarray, bins: int = 128) -> float:
    hist, _ = np.histogram(arr, bins=bins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.5
    p = hist / total
    omega = np.cumsum(p)
    centres = (np.arange(bins) + 0.5) / bins
    mean = np.cumsum(p * centres)
    mean_total = mean[-1]
    variance = (mean_total * omega - mean) ** 2 / np.clip(omega * (1 - omega), 1e-12, None)
    return float(centres[int(np.argmax(variance))])


def apply_colormap(values: np.ndarray) -> np.ndarray:
    """Map [0, 1] values to an "inferno"-like RGB ramp without matplotlib."""
    stops = np.array(
        [
            [0.0, 0.0, 4.0],
            [40.0, 11.0, 84.0],
            [101.0, 21.0, 110.0],
            [160.0, 35.0, 94.0],
            [212.0, 72.0, 66.0],
            [245.0, 130.0, 32.0],
            [252.0, 253.0, 191.0],
        ],
        dtype=np.float32,
    )
    positions = np.linspace(0.0, 1.0, len(stops), dtype=np.float32)
    clipped = np.clip(values, 0.0, 1.0).ravel()
    idx = np.searchsorted(positions, clipped, side="right") - 1
    idx = np.clip(idx, 0, len(stops) - 2)
    low = positions[idx]
    frac = (clipped - low) / (positions[idx + 1] - low)
    rgb = stops[idx] * (1 - frac)[:, None] + stops[idx + 1] * frac[:, None]
    return rgb.reshape(values.shape + (3,)).astype(np.float32)


def resize_map(values: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray((np.clip(values, 0, 1) * 255).astype(np.uint8), mode="L")
    return np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0


def overlay_heatmap(display: Image.Image, heatmap: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """Blend a normalised heat-map over the scan; caller provides the display-sized RGB image."""
    base = np.asarray(display.convert("RGB"), dtype=np.float32) / 255.0
    heat = resize_map(heatmap, base.shape[0])
    mask = np.clip(heat * 2.2, 0.0, 1.0)[..., None]
    colours = apply_colormap(heat)
    blended = base * (1 - mask * alpha) + colours * (mask * alpha)
    return Image.fromarray((np.clip(blended, 0, 1) * 255).astype(np.uint8), mode="RGB")


def to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def to_data_url(image: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(to_png_bytes(image)).decode("ascii")
