"""Deterministic stand-in predictor used until a trained CNN checkpoint exists.

Pipeline: suppress background texture with a difference-of-Gaussians filter, mask the
extracranial band, take the strongest connected candidate region, measure its position,
extent, intensity, heterogeneity and boundary compactness, then map those measurements onto
the three tumour classes with fixed, documented rules. It is reproducible and image-derived,
but it is *not* the report's 16-/25-layer CNN, and every response is labelled demo output.
"""

from __future__ import annotations

import time

import numpy as np

from .. import config
from ..imaging import gaussian_blur, otsu_threshold, resize_map
from .base import PredictionResult

CLASS_NAMES = tuple(config.CLASS_NAMES)  # glioma, meningioma, pituitary
ANALYSIS_SIZE = 96


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> dict[str, float]:
    scaled = logits / temperature
    exp = np.exp(scaled - scaled.max())
    values = exp / exp.sum()
    return {name: round(float(value), 6) for name, value in zip(CLASS_NAMES, values)}


def _entropy(arr: np.ndarray) -> float:
    hist, _ = np.histogram(arr, bins=64, range=(0.0, 1.0))
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum() / 6.0)


def _erode(mask: np.ndarray, steps: int) -> np.ndarray:
    """Four-neighbour binary erosion; absent neighbours (outside the frame) count as background."""
    out = mask.astype(bool)
    for _ in range(steps):
        padded = np.pad(out, 1, constant_values=False)
        out = (
            padded[1:-1, 1:-1]
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
    return out


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected labelling of a boolean mask; returns the label map and the label count."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    current = 0
    heights, widths = mask.shape
    for start_y in range(heights):
        for start_x in range(widths):
            if not mask[start_y, start_x] or labels[start_y, start_x]:
                continue
            current += 1
            stack = [(start_y, start_x)]
            labels[start_y, start_x] = current
            while stack:
                y, x = stack.pop()
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < heights and 0 <= nx < widths and mask[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = current
                        stack.append((ny, nx))
    return labels, current


def _largest_label(mask: np.ndarray) -> np.ndarray:
    labels, count = _label(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    return labels == int(np.argmax(sizes[1:]) + 1)


class HeuristicPredictor:
    model_id = "demo-heuristic"
    backend_name = "heuristic"
    demo_mode = True

    def __init__(self, input_size: int = 128) -> None:
        self.input_size = input_size

    def _saliency(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        size = arr.shape[0]
        fine = gaussian_blur(arr, max(1.0, size * 0.05))
        coarse = gaussian_blur(arr, max(2.0, size * 0.16))
        response = np.clip(fine - coarse, 0.0, None)  # bright lesions against local context
        dark = np.clip(coarse - fine, 0.0, None)
        response = gaussian_blur(response + 0.3 * dark, 1.5)

        brain = arr > otsu_threshold(arr) * 0.62
        disk = _largest_label(brain)
        # The extracranial band is bright and hugs the mask edge, so peel it off before scoring.
        interior = _erode(disk, max(3, int(size * 0.11)))
        if interior.sum() < 0.15 * disk.sum():
            interior = _erode(disk, max(3, int(size * 0.05)))
        response = response * interior

        grain = float(np.std((arr - gaussian_blur(arr, 1.0))[interior])) if interior.any() else 0.0
        peak = float(response.max())
        heatmap = response / peak if peak > 1e-6 else response
        floor = max(6.0 * grain, peak * 0.5)
        return np.clip(heatmap, 0.0, 1.0).astype(np.float32), interior, min(0.99, floor / max(peak, 1e-6))

    @staticmethod
    def _perimeter(region: np.ndarray) -> int:
        padded = np.pad(region, 1, constant_values=False)
        count = 0
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbour = padded[1 + dy : 1 + dy + region.shape[0], 1 + dx : 1 + dx + region.shape[1]]
            count += int(np.sum(region & ~neighbour))
        return count

    @classmethod
    def _measure(
        cls, heatmap: np.ndarray, threshold: float, fine: np.ndarray, interior: np.ndarray, arr: np.ndarray
    ) -> dict[str, float]:
        def base(measured: bool, candidates: int) -> dict[str, float]:
            return {
                "centroid_x": 0.5,
                "centroid_y": 0.5,
                "lesion_area_fraction": 0.0,
                "lesion_intensity": 0.0,
                "heterogeneity": 0.0,
                "boundary_compactness": 0.0,
                "candidate_count": float(candidates),
                "edge_energy": round(float(np.mean(np.hypot(*np.gradient(arr)))), 4),
                "entropy": round(_entropy(arr), 4),
                "contrast_range": round(float(arr.max() - arr.min()), 4),
                "detection_threshold": round(threshold, 4),
                "detected": float(measured),
            }

        labels, count = _label(heatmap > threshold)
        grid = np.linspace(0.0, 1.0, heatmap.shape[0])
        xs, ys = np.meshgrid(grid, grid)
        interior_area = max(float(interior.sum()), 1.0)

        best_score = 0.0
        best: np.ndarray | None = None
        for value in range(1, count + 1):
            region = labels == value
            area = float(region.sum())
            if area < 6 or area > 0.6 * interior_area:
                continue
            compactness = (cls._perimeter(region) ** 2) / (4 * np.pi * area)
            if compactness > 4.0:
                # Thin arcs left over from the brain boundary, not mass-like lesions.
                continue
            # Compact, strong and reasonably large regions look like a mass; thin arcs do not.
            score = float(heatmap[region].mean()) * np.sqrt(area) / max(compactness, 1.0)
            if score > best_score:
                best_score, best = score, region

        if best is None:
            return base(False, count)

        values = fine[best]
        area = float(best.sum())
        compactness = (cls._perimeter(best) ** 2) / (4 * np.pi * area)
        result = base(True, count)
        result.update(
            {
                "centroid_x": round(float(xs[best].mean()), 4),
                "centroid_y": round(float(ys[best].mean()), 4),
                "lesion_area_fraction": round(area / interior_area, 4),
                "lesion_intensity": round(float(values.mean()), 4),
                "heterogeneity": round(float(values.std()), 4),
                "boundary_compactness": round(float(compactness), 4),
            }
        )
        return result

    def analyse(self, arr: np.ndarray) -> dict[str, object]:
        resized = resize_map(arr, ANALYSIS_SIZE) if arr.shape[0] != ANALYSIS_SIZE else arr.astype(np.float32)
        smooth = gaussian_blur(resized, max(1.0, ANALYSIS_SIZE * 0.05))
        heatmap, interior, threshold = self._saliency(resized)
        return {
            "heatmap": heatmap,
            "measurements": self._measure(heatmap, threshold, smooth, interior, resized),
        }

    def score(self, m: dict[str, float]) -> tuple[np.ndarray, list[str], float]:
        cx, cy = m["centroid_x"], m["centroid_y"]
        elliptical_radius = float(np.hypot((cx - 0.5) / 0.42, (cy - 0.52) / 0.46))
        sellar = abs(cx - 0.5) < 0.11 and cy > 0.58
        peripheral = elliptical_radius > 0.66
        detected = bool(m["detected"])

        counts = np.array([1426.0, 708.0, 930.0])  # Table I slice counts: glioma, meningioma, pituitary
        prior = np.log(counts)
        prior -= prior.mean()
        scores = np.zeros(3)
        cues: list[str] = []

        if not detected:
            cues.append("No lesion candidate crossed the detection threshold, so the class scores stay near the dataset prior.")
            return prior, cues, 3.0

        if sellar:
            scores[2] += 2.4
            cues.append(
                f"The candidate is midline and low (centroid {cx:.2f}, {cy:.2f}; elliptical radius {elliptical_radius:.2f}), "
                "the pituitary region described in section 1.1 of the report."
            )
        elif peripheral:
            scores[1] += 2.2
            cues.append(
                f"The candidate is extra-axial, near the surface of the brain (elliptical radius {elliptical_radius:.2f}), "
                "which matches meningiomas growing on the meninges."
            )
        else:
            scores[0] += 1.8
            cues.append(
                f"The candidate sits inside the parenchyma (elliptical radius {elliptical_radius:.2f}), the intra-axial "
                "pattern the report describes for gliomas."
            )

        if m["lesion_area_fraction"] > 0.06:
            scores[0] += 0.8
            cues.append(f"It is extensive, covering {m['lesion_area_fraction'] * 100:.1f}% of the brain area in this slice.")
        if m["heterogeneity"] > 0.11:
            scores[0] += 0.8
            cues.append(f"Intensity inside it is uneven (std {m['heterogeneity']:.2f}), typical of infiltrative glioma.")
        if m["boundary_compactness"] > 1.9:
            scores[0] += 0.6
            cues.append(f"The outline is irregular (compactness {m['boundary_compactness']:.2f}, a circle would be 1.00).")
        if m["heterogeneity"] <= 0.11 and m["boundary_compactness"] <= 1.9:
            scores[1] += 0.7
            cues.append(
                f"It is fairly homogeneous (std {m['heterogeneity']:.2f}) with a smooth border "
                f"(compactness {m['boundary_compactness']:.2f})."
            )
        if m["lesion_intensity"] > 0.62:
            scores[1] += 0.4
            cues.append(f"It reads brighter than its surroundings (mean intensity {m['lesion_intensity']:.2f}).")
        if m["candidate_count"] > 3:
            scores[0] += 0.3
            cues.append(f"{int(m['candidate_count'])} separate bright regions were found instead of one defined mass.")

        return prior + scores, cues, 1.0

    def predict(self, gray_normalized: np.ndarray) -> PredictionResult:
        started = time.perf_counter()
        analysis = self.analyse(gray_normalized)
        logits, cues, temperature = self.score(analysis["measurements"])
        probabilities = _softmax(logits, temperature=temperature)
        best = max(probabilities, key=probabilities.get)
        return PredictionResult(
            predicted_class=best,
            probabilities=probabilities,
            backend=self.backend_name,
            model_id=self.model_id,
            demo_mode=True,
            heatmap=analysis["heatmap"],
            heatmap_method="lesion-candidate saliency (demo predictor)",
            input_size=int(gray_normalized.shape[0]),
            features=analysis["measurements"],
            cues=cues,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            notes=[
                "Class names, counts and priors follow Table I of the report (glioma 1426, meningioma 708, pituitary 930 slices).",
                "Not the report's CNN: replace it by training with backend/train/train.py and adding the checkpoint to backend/checkpoints/.",
            ],
        )
