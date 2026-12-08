"""PDF export for a saved prediction, built with reportlab platypus."""

from __future__ import annotations

import io
from datetime import datetime

from fastapi import HTTPException
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from PIL import Image as PILImage

from .. import config, storage


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontSize=16, leading=20, alignment=0),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=11, leading=14, textColor=colors.HexColor("#334155")),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontSize=9.5, leading=13),
        "small": ParagraphStyle("small", parent=base["BodyText"], fontSize=8, leading=10, textColor=colors.HexColor("#64748b")),
    }


BAR_COLORS = {
    "glioma": "#f97316",
    "meningioma": "#2dd4bf",
    "pituitary": "#a78bfa",
    "no_tumor": "#64748b",
}

BAR_WIDTH = 87 * mm


def _bar(value: float, class_key: str) -> Table:
    filled = max(0.0, min(1.0, value)) * BAR_WIDTH
    bar = Table(
        [["", ""]],
        colWidths=[max(filled, 0.5), max(BAR_WIDTH - filled, 0.5)],
        rowHeights=[3.4 * mm],
    )
    bar.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), colors.HexColor(BAR_COLORS.get(class_key, "#0f766e"))),
                ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#e2e8f0")),
            ]
        )
    )
    return bar


def _prob_table(row: dict) -> Table:
    data = [["Class", "Probability", "Confidence bar"]]
    for key, value in sorted(row["probabilities"].items(), key=lambda item: item[1], reverse=True):
        data.append([key.replace("_", " ").title(), f"{value * 100:.1f}%", _bar(value, key)])
    table = Table(data, colWidths=[45 * mm, 30 * mm, 95 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _scan_block(row: dict) -> list:
    blocks: list = []
    for key, caption in (("heatmap_path", "Heat-map overlay"), ("image_path", "Uploaded slice")):
        relative = row.get(key)
        if not relative:
            continue
        path = storage.absolute_path(relative)
        if not path.exists():
            continue
        with PILImage.open(path) as image:
            width, height = image.size
        scale = 70 * mm / width
        blocks.append(Image(str(path), width=width * scale, height=height * scale))
        blocks.append(Paragraph(caption, _styles()["small"]))
        blocks.append(Spacer(1, 4 * mm))
    return blocks


def build_pdf(row: dict) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"Brain tumour report {row['id']}",
    )
    styles = _styles()
    created = datetime.fromisoformat(row["created_at"]).strftime("%d %b %Y %H:%M UTC")
    verdict = f"{row['predicted_class'].replace('_', ' ').title()} - {row['confidence'] * 100:.1f}% confidence"

    story = [
        Paragraph("MRI brain tumour classification report", styles["title"]),
        Paragraph(
            f"Record {row['id']} &nbsp;|&nbsp; generated {created} &nbsp;|&nbsp; model <b>{row['model_id']}</b> "
            f"({row['predictor_backend']})",
            styles["small"],
        ),
        Spacer(1, 6 * mm),
        Paragraph("Findings", styles["h2"]),
        Paragraph(verdict, styles["body"]),
        Spacer(1, 3 * mm),
        _prob_table(row),
        Spacer(1, 6 * mm),
    ]
    if row.get("note") or row.get("patient_ref"):
        story += [
            Paragraph("Requesting detail", styles["h2"]),
            Paragraph(f"Patient reference: {row.get('patient_ref') or '-'}", styles["body"]),
            Paragraph(f"Clinical note: {row.get('note') or '-'}", styles["body"]),
            Spacer(1, 4 * mm),
        ]

    story += _scan_block(row)

    story += [
        Paragraph("Why this class", styles["h2"]),
    ]
    for cue in row.get("cues") or []:
        story.append(Paragraph(f"&bull; {cue}", styles["body"]))
    story += [
        Spacer(1, 4 * mm),
        Paragraph("Measurements", styles["h2"]),
        Paragraph(", ".join(f"{k} = {v}" for k, v in (row.get("features") or {}).items()) or "-", styles["small"]),
        Spacer(1, 6 * mm),
        Paragraph("Disclaimer", styles["h2"]),
        Paragraph(config.DISCLAIMER, styles["small"]),
    ]

    # Cues and features are stored as JSON columns by the predict route.
    doc.build(story)
    content = buffer.getvalue()
    if not content:
        raise HTTPException(500, detail="Could not render the PDF report.")
    return content
