"""Service metadata: health, model catalogue, and the report's benchmark numbers."""

from __future__ import annotations

from fastapi import APIRouter

from .. import __version__, config
from ..data import benchmark
from ..predictors import active_backend, checkpoints
from ..predictors.base import DEMO_DISCLAIMER

router = APIRouter(prefix="/api", tags=["system"])


def _arch_meta(arch: str | None) -> dict:
    match = next((m for m in benchmark.MODELS if m["id"] == (arch or "")), None)
    return match or {}


@router.get("/health", summary="Service status and active predictor")
def health() -> dict:
    from .. import database

    return {
        "status": "ok",
        "version": __version__,
        "predictor": active_backend(),
        "classes": config.CLASS_NAMES,
        "max_upload_bytes": config.MAX_UPLOAD_BYTES,
        "database": str(config.DATABASE_PATH),
        "predictions": database.summary_stats()["total"],
        "frontend_built": (config.FRONTEND_DIST / "index.html").exists(),
    }


@router.get("/models", summary="Models this service can run")
def models() -> dict:
    served = []
    for entry in checkpoints():
        meta = _arch_meta(entry.get("arch"))
        metrics = entry.get("metrics") or {}
        served.append(
            {
                "id": entry["model_id"],
                "label": f"{meta.get('label', entry['model_id'])} (trained checkpoint)",
                "kind": "checkpoint",
                "available": True,
                "layers": meta.get("layers"),
                "input_size": meta.get("input", ""),
                "classes": config.CLASS_NAMES,
                "metrics": metrics,
            }
        )
    served.append(
        {
            "id": "demo-heuristic",
            "label": "Demo predictor - deterministic image statistics",
            "kind": "demo",
            "available": True,
            "layers": None,
            "input_size": "128 or 227 (resampled)",
            "classes": config.CLASS_NAMES,
            "metrics": {},
            "warning": DEMO_DISCLAIMER,
        }
    )
    return {
        "backend": active_backend(),
        "served_models": served,
        "report_models": benchmark.MODELS,
        "dataset": benchmark.DATASET,
        "optimizers": benchmark.OPTIMIZERS,
    }


@router.get("/benchmark", summary="Tables I-III and per-class accuracies from the report")
def benchmark_results() -> dict:
    return benchmark.payload()
