"""Predictor selection: real CNN when a checkpoint exists, deterministic demo otherwise."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException

from .. import config
from .base import DEMO_DISCLAIMER, PredictionResult, Predictor
from .heuristic import HeuristicPredictor

_cache: dict[str, Predictor] = {}

DEMO_IDS = {"demo", "demo-heuristic"}


def is_demo_request(model_id: str | None) -> bool:
    return model_id is not None and model_id in DEMO_IDS


def torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def checkpoints() -> list[dict]:
    if not torch_available():
        return []
    from .torch_cnn import discover_checkpoints

    return discover_checkpoints()


def _checkpoint_path(model_id: str | None) -> Path | None:
    options = checkpoints()
    if not options:
        return None
    if model_id:
        match = next((o for o in options if o["model_id"] == model_id), None)
        if match is None:
            raise HTTPException(404, detail=f"No checkpoint named {model_id!r}. Available: {', '.join(o['model_id'] for o in options)}")
        return Path(match["path"])
    return Path(options[0]["path"])


@lru_cache(maxsize=8)
def _heuristic(input_size: int) -> Predictor:
    return HeuristicPredictor(input_size=input_size)


def resolve(model_id: str | None = None) -> Predictor:
    mode = config.PREDICTOR
    if is_demo_request(model_id):
        checkpoint = None
    else:
        checkpoint = _checkpoint_path(model_id) if mode in {"auto", "torch"} else None

    if checkpoint is not None:
        key = checkpoint.stem
        if key not in _cache:
            from .torch_cnn import TorchCNNPredictor

            _cache[key] = TorchCNNPredictor(checkpoint, model_id=key)
        return _cache[key]

    if mode == "torch":
        raise HTTPException(
            503,
            detail="BRAIN_TUMOR_PREDICTOR=torch but no checkpoint was found. Train one with backend/train/train.py.",
        )

    input_size = 227 if model_id in {"cnn25", "model2"} else 128
    return _heuristic(input_size)


def active_backend() -> dict:
    options = checkpoints()
    demo_mode = not bool(options) or config.PREDICTOR == "heuristic"
    return {
        "requested_mode": config.PREDICTOR,
        "torch_installed": torch_available(),
        "checkpoints": options,
        "using": options[0]["model_id"] if options and config.PREDICTOR in {"auto", "torch"} else "demo-heuristic",
        "demo_mode": demo_mode,
        "disclaimer": DEMO_DISCLAIMER if demo_mode else config.DISCLAIMER,
    }


__all__ = ["PredictionResult", "active_backend", "checkpoints", "resolve", "torch_available"]
