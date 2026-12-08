"""Shared predictor interface and result container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

DEMO_DISCLAIMER = (
    "Stand-in predictor: no trained CNN checkpoint was found, so the values below come from "
    "deterministic image statistics, not from the 16-/25-layer networks of the project report. "
    "Train with backend/train/train.py and drop the .pt file into backend/checkpoints/ to switch "
    "to real inference."
)


@dataclass
class PredictionResult:
    predicted_class: str
    probabilities: dict[str, float]
    backend: str
    model_id: str
    demo_mode: bool
    heatmap: np.ndarray | None
    heatmap_method: str
    input_size: int
    features: dict[str, float]
    cues: list[str]
    latency_ms: float
    notes: list[str] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        return self.probabilities[self.predicted_class]


class Predictor(Protocol):
    model_id: str
    backend_name: str
    demo_mode: bool

    def predict(self, gray_normalized: np.ndarray) -> PredictionResult: ...
