"""Loads a checkpoint produced by ``backend/train/train.py`` and runs real inference.

Grad-CAM is used for the heat-map, matching the convolutional-feature explanation the
report's CNN layers support. Torch is imported lazily so the API also runs on machines
with only the CPU/web dependencies installed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .. import config
from .base import PredictionResult

_CANDIDATE_ARCHS = {"cnn16": 128, "cnn25": 227}


def discover_checkpoints(directory: Path | None = None) -> list[dict]:
    directory = directory or config.CHECKPOINT_DIR
    found = []
    if not directory.exists():
        return found
    for path in sorted(directory.glob("*.pt")):
        meta_path = path.with_suffix(".json")
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
            except json.JSONDecodeError:
                meta = {}
        found.append({"model_id": path.stem, "path": str(path), "metrics": meta.get("metrics", {}), "arch": meta.get("arch")})
    return found


class TorchCNNPredictor:
    backend_name = "torch-cnn"
    demo_mode = False

    def __init__(self, checkpoint: Path, model_id: str) -> None:
        import torch

        from train.models import build_model

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.arch = payload.get("arch", "cnn25")
        self.input_size = int(payload.get("input_size", _CANDIDATE_ARCHS.get(self.arch, 128)))
        self.classes = list(payload.get("classes", config.CLASS_NAMES))
        self.model = build_model(self.arch, num_classes=len(self.classes))
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.metrics = payload.get("metrics", {})
        self.torch = torch
        self.model_id = model_id
        self._conv_module = self._find_last_conv()

    def _find_last_conv(self):
        import torch.nn as nn

        last = None
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                last = module
        if last is None:
            raise RuntimeError("Checkpoint has no convolutional layer; Grad-CAM is unavailable.")
        return last

    def _grad_cam(self, tensor, class_index: int) -> np.ndarray:
        """Gradient-weighted Class Activation Mapping on the last convolutional layer."""
        activations: dict[str, object] = {}
        gradients: dict[str, object] = {}

        def capture_activation(module, inputs, output):
            activations["a"] = output

        def capture_gradient(module, grad_input, grad_output):
            gradients["g"] = grad_output[0]

        forward_handle = self._conv_module.register_forward_hook(capture_activation)
        backward_handle = self._conv_module.register_full_backward_hook(capture_gradient)
        try:
            logits = self.model.forward_logits(tensor)
            self.model.zero_grad(set_to_none=True)
            logits[0, class_index].backward()
        finally:
            forward_handle.remove()
            backward_handle.remove()

        activation = activations["a"].detach().cpu().numpy()  # (1, C, h, w)
        gradient = gradients["g"].detach().cpu().numpy()
        weights = gradient.mean(axis=(2, 3), keepdims=True)
        cam = np.maximum((activation * weights).sum(axis=1), 0.0)[0]
        peak = float(cam.max())
        return (cam / peak).astype(np.float32) if peak > 1e-6 else cam.astype(np.float32)

    def predict(self, gray_normalized: np.ndarray) -> PredictionResult:
        from ..imaging import resize, resize_map, to_gray
        from PIL import Image

        started = time.perf_counter()
        source = Image.fromarray((np.clip(gray_normalized, 0, 1) * 255).astype(np.uint8), mode="L")
        prepared = to_gray(resize(source, self.input_size))
        tensor = self.torch.from_numpy(np.asarray(prepared, dtype=np.float32) / 255.0)
        tensor = tensor.unsqueeze(0).unsqueeze(0)

        with self.torch.no_grad():
            logits = self.model.forward_logits(tensor)[0]
        probabilities = self.torch.softmax(logits, dim=0).tolist()
        index = int(self.torch.argmax(logits).item())
        class_name = self.classes[index]

        try:
            heatmap = self._grad_cam(tensor, index)
            method = "Grad-CAM on the final convolutional layer"
        except Exception as exc:  # keep the prediction even if the explanation fails
            heatmap = resize_map(gray_normalized, self.input_size)
            method = f"Grad-CAM unavailable ({exc.__class__.__name__})"

        probs = {name: round(float(value), 6) for name, value in zip(self.classes, probabilities)}
        ranking = sorted(probs.items(), key=lambda item: item[1], reverse=True)
        return PredictionResult(
            predicted_class=class_name,
            probabilities=probs,
            backend=self.backend_name,
            model_id=self.model_id,
            demo_mode=False,
            heatmap=heatmap,
            heatmap_method=method,
            input_size=self.input_size,
            features={
                "logit_margin": round(float(ranking[0][1] - ranking[1][1]), 6),
                "entropy": round(float(-sum(p * np.log(p + 1e-12) for p in probabilities)), 6),
            },
            cues=[
                f"{self.arch.upper()} checkpoint reported {ranking[0][1] * 100:.1f}% {class_name}.",
                f"Runner-up {ranking[1][0]} at {ranking[1][1] * 100:.1f}%; margin drives the uncertainty bar.",
            ],
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            notes=[
                f"Trained on {self.input_size}x{self.input_size} single-channel MRI slices.",
                "Validation/testing accuracy of this checkpoint is served by /api/models.",
            ],
        )
