"""SQLite persistence for prediction history. Deliberately dependency-free."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    model_id TEXT NOT NULL,
    predictor_backend TEXT NOT NULL,
    demo_mode INTEGER NOT NULL,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities TEXT NOT NULL,
    cues TEXT NOT NULL DEFAULT '[]',
    features TEXT NOT NULL DEFAULT '{}',
    heatmap_method TEXT NOT NULL,
    input_size INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    patient_ref TEXT,
    note TEXT,
    review_status TEXT NOT NULL DEFAULT 'pending',
    image_path TEXT NOT NULL,
    heatmap_path TEXT,
    latency_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_class ON predictions (predicted_class);
"""


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    config.ensure_dirs()
    conn = sqlite3.connect(config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(predictions)")}
        for column, definition in (
            ("cues", "TEXT NOT NULL DEFAULT '[]'"),
            ("features", "TEXT NOT NULL DEFAULT '{}'"),
        ):
            if column not in existing:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {column} {definition}")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def insert_prediction(row: dict[str, Any]) -> dict[str, Any]:
    row.setdefault("id", new_id())
    row.setdefault("created_at", now_iso())
    row["probabilities"] = json.dumps(row["probabilities"])
    row["cues"] = json.dumps(row.get("cues", []))
    row["features"] = json.dumps(row.get("features", {}))
    row["demo_mode"] = int(bool(row["demo_mode"]))
    columns = ", ".join(row)
    placeholders = ", ".join(f":{key}" for key in row)
    with connect() as conn:
        conn.execute(f"INSERT INTO predictions ({columns}) VALUES ({placeholders})", row)
    return get_prediction(row["id"])  # type: ignore[return-value]


def _decode(record: sqlite3.Row) -> dict[str, Any]:
    data = dict(record)
    data["probabilities"] = json.loads(data["probabilities"])
    data["cues"] = json.loads(data.get("cues") or "[]")
    data["features"] = json.loads(data.get("features") or "{}")
    data["demo_mode"] = bool(data["demo_mode"])
    return data


def get_prediction(prediction_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        record = conn.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
    return _decode(record) if record else None


def list_predictions(
    *, limit: int = 50, offset: int = 0, predicted_class: str | None = None, search: str | None = None
) -> tuple[list[dict[str, Any]], int]:
    clauses, params = [], []
    if predicted_class:
        clauses.append("predicted_class = ?")
        params.append(predicted_class)
    if search:
        clauses.append("(filename LIKE ? OR patient_ref LIKE ? OR note LIKE ?)")
        params.extend([f"%{search}%"] * 3)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) AS n FROM predictions {where}", params).fetchone()["n"]
        rows = conn.execute(
            f"SELECT * FROM predictions {where} ORDER BY datetime(created_at) DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
    return [_decode(row) for row in rows], total


def set_review_status(prediction_id: str, status: str) -> dict[str, Any] | None:
    with connect() as conn:
        conn.execute("UPDATE predictions SET review_status = ? WHERE id = ?", (status, prediction_id))
    return get_prediction(prediction_id)


def delete_prediction(prediction_id: str) -> bool:
    with connect() as conn:
        cursor = conn.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
    return cursor.rowcount > 0


def class_breakdown() -> dict[str, int]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT predicted_class, COUNT(*) AS n FROM predictions GROUP BY predicted_class"
        ).fetchall()
    return {row["predicted_class"]: row["n"] for row in rows}


def summary_stats() -> dict[str, Any]:
    with connect() as conn:
        total = conn.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()["n"]
        averages = conn.execute(
            "SELECT AVG(confidence) AS mean_confidence, AVG(latency_ms) AS mean_latency FROM predictions"
        ).fetchone()
        backends = conn.execute(
            "SELECT predictor_backend, COUNT(*) AS n FROM predictions GROUP BY predictor_backend"
        ).fetchall()
        daily = conn.execute(
            """
            SELECT date(created_at) AS day, COUNT(*) AS n
            FROM predictions
            WHERE created_at >= date('now', '-13 days')
            GROUP BY day
            ORDER BY day
            """
        ).fetchall()
    return {
        "total": total,
        "mean_confidence": averages["mean_confidence"],
        "mean_latency_ms": averages["mean_latency"],
        "by_backend": {row["predictor_backend"]: row["n"] for row in backends},
        "by_class": class_breakdown(),
        "daily": [dict(row) for row in daily],
    }
