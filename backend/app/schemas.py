"""Response contracts shared by the routers and the React client."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    name: str
    label: str
    probability: float


class PredictionResponse(BaseModel):
    id: str
    created_at: str
    filename: str
    model_id: str
    predictor_backend: str
    demo_mode: bool
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    ranked_probabilities: list[ClassProbability]
    heatmap_method: str
    heatmap_available: bool
    input_size: int
    width: int
    height: int
    latency_ms: float
    features: dict[str, float]
    cues: list[str]
    notes: list[str]
    disclaimer: str
    image_url: str
    heatmap_url: str
    scan_preview: str = Field(description="Base64 data URL of the uploaded slice.")
    heatmap_preview: str = Field(description="Base64 data URL of the heat-map overlay.")
    patient_ref: str | None = None
    note: str | None = None


class PredictionSummary(BaseModel):
    id: str
    created_at: str
    filename: str
    predicted_class: str
    confidence: float
    model_id: str
    predictor_backend: str
    demo_mode: bool
    heatmap_url: str | None
    image_url: str
    patient_ref: str | None
    review_status: str


class PredictionList(BaseModel):
    items: list[PredictionSummary]
    total: int
    limit: int
    offset: int


class StatsResponse(BaseModel):
    total: int
    mean_confidence: float | None
    mean_latency_ms: float | None
    by_class: dict[str, int]
    by_backend: dict[str, int]
    daily: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    version: str
    predictor: dict[str, Any]
    classes: list[str]
    max_upload_bytes: int
    frontend_built: bool


class ModelCatalog(BaseModel):
    active_backend: dict[str, Any]
    served_models: list[dict[str, Any]]
    report_models: list[dict[str, Any]]
    dataset: dict[str, Any]
    optimizers: list[dict[str, str]]
