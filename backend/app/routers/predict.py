"""Prediction endpoints: upload an MRI slice, get a classification plus heat-map."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image

from .. import config, database, storage
from ..imaging import normalize, open_upload, to_gray
from ..predictors import resolve
from ..schemas import ClassProbability, PredictionResponse

router = APIRouter(prefix="/api", tags=["predict"])

LABELS = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary", "no_tumor": "No tumour"}


def label_for(name: str) -> str:
    return LABELS.get(name, name.replace("_", " ").title())


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(..., description="MRI slice as PNG/JPEG/BMP/WEBP/TIFF."),
    model_id: str | None = Form(default=None, description="Checkpoint id, e.g. cnn25. Omit for the active model."),
    patient_ref: str | None = Form(default=None, max_length=80),
    note: str | None = Form(default=None, max_length=500),
) -> PredictionResponse:
    payload = await file.read()
    if not payload:
        raise HTTPException(400, detail="The uploaded file is empty.")
    if len(payload) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, detail=f"File exceeds the {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

    try:
        source = open_upload(payload)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc

    gray = to_gray(source)
    display = gray.resize((256, 256), Image.BILINEAR)
    predictor = resolve(model_id)
    result = predictor.predict(normalize(gray.resize((predictor.input_size, predictor.input_size), Image.BILINEAR)))

    prediction_id = database.new_id()
    artifacts = storage.write_prediction_artifacts(prediction_id, display, result.heatmap)

    record = {
        "id": prediction_id,
        "filename": Path(file.filename or "upload").name,
        "model_id": result.model_id,
        "predictor_backend": result.backend,
        "demo_mode": result.demo_mode,
        "predicted_class": result.predicted_class,
        "confidence": result.confidence,
        "probabilities": result.probabilities,
        "cues": result.cues,
        "features": result.features,
        "heatmap_method": result.heatmap_method,
        "input_size": result.input_size,
        "width": source.width,
        "height": source.height,
        "patient_ref": patient_ref,
        "note": note,
        "image_path": artifacts["image_path"],
        "heatmap_path": artifacts["heatmap_path"],
        "latency_ms": result.latency_ms,
    }
    saved = database.insert_prediction(record)

    ranked = sorted(result.probabilities.items(), key=lambda item: item[1], reverse=True)
    return PredictionResponse(
        id=saved["id"],
        created_at=saved["created_at"],
        filename=saved["filename"],
        model_id=result.model_id,
        predictor_backend=result.backend,
        demo_mode=result.demo_mode,
        predicted_class=result.predicted_class,
        confidence=round(result.confidence, 6),
        probabilities=result.probabilities,
        ranked_probabilities=[
            ClassProbability(name=name, label=label_for(name), probability=round(value, 6)) for name, value in ranked
        ],
        heatmap_method=result.heatmap_method,
        heatmap_available=result.heatmap is not None,
        input_size=result.input_size,
        width=source.width,
        height=source.height,
        latency_ms=result.latency_ms,
        features=result.features,
        cues=result.cues,
        notes=result.notes,
        disclaimer=config.DISCLAIMER,
        image_url=artifacts["image_url"],
        heatmap_url=artifacts["heatmap_url"],
        scan_preview=artifacts["scan_preview"],
        heatmap_preview=artifacts["heatmap_preview"],
        patient_ref=patient_ref,
        note=note,
    )


@router.get("/samples")
def samples() -> list[dict[str, str]]:
    if not config.SAMPLE_DIR.exists():
        return []
    items = []
    for path in sorted(config.SAMPLE_DIR.glob("*.png")):
        items.append({"name": path.stem.replace("_", " "), "url": f"/samples/{path.name}", "hint": path.stem.split("_")[0]})
    return items
