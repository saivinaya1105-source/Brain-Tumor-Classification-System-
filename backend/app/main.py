"""FastAPI application for CNN-based MRI brain tumour detection and classification.

Run from the backend directory:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, config, database
from .data.samples import ensure_samples
from .routers import predict, predictions, system


@asynccontextmanager
async def lifespan(_: FastAPI):
    config.ensure_dirs()
    database.init_db()
    ensure_samples()
    yield


app = FastAPI(
    title="MRI Brain Tumour Classification API",
    version=__version__,
    description=(
        "Back end for the project 'Convolution Neural Network based MRI Brain Tumour "
        "Identification'. Classifies MRI slices into glioma / meningioma / pituitary, returns a "
        "heat-map explanation, keeps prediction history with PDF and JSON reports, and serves the "
        "accuracy tables from the report."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(system.router)
app.include_router(predict.router)
app.include_router(predictions.router)

# The directories must exist before the mounts below are created; the lifespan handler
# repeats this so a fresh clone still populates them on start.
config.ensure_dirs()
ensure_samples()

app.mount("/files", StaticFiles(directory=config.UPLOAD_DIR), name="prediction-files")
app.mount("/samples", StaticFiles(directory=config.SAMPLE_DIR), name="sample-scans")

if (config.FRONTEND_DIST / "index.html").exists():
    # Registered last so /api, /files and /samples keep priority; the catch-all gives the
    # React router its deep links (/history, /benchmark, ...) while static chunks are served
    # straight from disk.
    app.mount("/assets", StaticFiles(directory=config.FRONTEND_DIST / "assets"), name="frontend-assets")

    @app.get("/{path:path}", include_in_schema=False)
    def single_page_app(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, detail=f"Unknown endpoint /{path}")
        candidate = (config.FRONTEND_DIST / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(config.FRONTEND_DIST.resolve()):
            return FileResponse(candidate)
        return FileResponse(config.FRONTEND_DIST / "index.html")

else:

    @app.get("/", include_in_schema=False)
    def index():
        return {
            "service": "MRI Brain Tumour Classification API",
            "version": __version__,
            "docs": "/docs",
            "endpoints": [
                "GET /api/health",
                "GET /api/models",
                "GET /api/benchmark",
                "POST /api/predict",
                "GET /api/samples",
                "GET /api/predictions",
                "GET /api/predictions/{id}",
                "POST /api/predictions/{id}/review",
                "GET /api/predictions/{id}/report.pdf",
                "GET /api/predictions/{id}/report.json",
                "GET /api/stats",
            ],
            "frontend": "Run `npm run dev` in frontend/, or `npm run build` so frontend/dist exists and is served here.",
        }
