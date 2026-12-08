"""Prediction history, statistics and report export."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Response

from .. import config, database
from ..predictors import active_backend
from .predict import label_for
from ..schemas import PredictionList, PredictionSummary, StatsResponse

router = APIRouter(prefix="/api", tags=["history"])

REVIEW_STATUSES = {"pending", "reviewed", "escalated"}


def _summary(row: dict) -> PredictionSummary:
    return PredictionSummary(
        id=row["id"],
        created_at=row["created_at"],
        filename=row["filename"],
        predicted_class=row["predicted_class"],
        confidence=round(row["confidence"], 4),
        model_id=row["model_id"],
        predictor_backend=row["predictor_backend"],
        demo_mode=row["demo_mode"],
        heatmap_url=f"/files/{row['heatmap_path']}" if row["heatmap_path"] else None,
        image_url=f"/files/{row['image_path']}",
        patient_ref=row["patient_ref"],
        review_status=row["review_status"],
    )


@router.get("/predictions", response_model=PredictionList)
def list_predictions(
    limit: int = Query(default=24, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    predicted_class: str | None = Query(default=None),
    search: str | None = Query(default=None, max_length=120),
) -> PredictionList:
    rows, total = database.list_predictions(
        limit=limit, offset=offset, predicted_class=predicted_class, search=search
    )
    return PredictionList(items=[_summary(row) for row in rows], total=total, limit=limit, offset=offset)


@router.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    data = database.summary_stats()
    return StatsResponse(**data)


@router.get("/predictions/{prediction_id}")
def get_prediction(prediction_id: str) -> dict:
    row = database.get_prediction(prediction_id)
    if not row:
        raise HTTPException(404, detail="Unknown prediction id.")
    row["class_label"] = label_for(row["predicted_class"])
    row["image_url"] = f"/files/{row['image_path']}"
    row["heatmap_url"] = f"/files/{row['heatmap_path']}" if row["heatmap_path"] else row["image_url"]
    row["report_url"] = f"/api/predictions/{row['id']}/report.pdf"
    row["ranked_probabilities"] = [
        {"name": name, "label": label_for(name), "probability": round(value, 4)}
        for name, value in sorted(row["probabilities"].items(), key=lambda item: item[1], reverse=True)
    ]
    return row


@router.post("/predictions/{prediction_id}/review")
def review(prediction_id: str, status: str = Query(..., description="pending | reviewed | escalated")) -> dict:
    if status not in REVIEW_STATUSES:
        raise HTTPException(422, detail=f"Status must be one of {sorted(REVIEW_STATUSES)}.")
    row = database.set_review_status(prediction_id, status)
    if not row:
        raise HTTPException(404, detail="Unknown prediction id.")
    return _summary(row).model_dump()


@router.delete("/predictions/{prediction_id}")
def delete(prediction_id: str) -> dict:
    if not database.delete_prediction(prediction_id):
        raise HTTPException(404, detail="Unknown prediction id.")
    return {"deleted": prediction_id}


@router.get("/predictions/{prediction_id}/report.json")
def report_json(prediction_id: str) -> dict:
    row = database.get_prediction(prediction_id)
    if not row:
        raise HTTPException(404, detail="Unknown prediction id.")
    return {
        "report_type": "MRI brain tumour classification",
        "generated_by": "CNN based MRI brain tumour identification - web demo",
        "disclaimer": config.DISCLAIMER,
        "record": {**row, "image_url": f"/files/{row['image_path']}", "heatmap_url": f"/files/{row['heatmap_path']}"},
        "backend": active_backend(),
    }


@router.get("/predictions/{prediction_id}/report.pdf")
def report_pdf(prediction_id: str) -> Response:
    from .reports import build_pdf

    row = database.get_prediction(prediction_id)
    if not row:
        raise HTTPException(404, detail="Unknown prediction id.")
    return Response(
        content=build_pdf(row),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="brain-tumour-report-{prediction_id}.pdf"'},
    )
