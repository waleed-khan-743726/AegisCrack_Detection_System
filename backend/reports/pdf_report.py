"""PDF inspection report: title/timestamp, summary stats, classification
breakdown, the crack table, and (when the caller has them on disk) the
original and overlay images."""
from __future__ import annotations

from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.reports._common import classification_rows, summary_rows
from backend.schemas.analysis_result import AnalysisResult

_PAGE_MARGIN = 18 * mm
_HEADER_BG = colors.HexColor("#2c3e50")


def _format_length(px: float, mm_value: float | None) -> str:
    return f"{mm_value:.2f} mm" if mm_value is not None else f"{px:.1f} px"


def _format_width(px: float, mm_value: float | None) -> str:
    return f"{mm_value:.3f} mm" if mm_value is not None else f"{px:.2f} px"


def _fit_image(path: str | Path, max_width: float, max_height: float) -> RLImage:
    with PILImage.open(path) as img:
        width_px, height_px = img.size
    scale = min(max_width / width_px, max_height / height_px)
    return RLImage(str(path), width=width_px * scale, height=height_px * scale)


def _header_table_style(header_rows: int = 1) -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, header_rows - 1), _HEADER_BG),
            ("TEXTCOLOR", (0, 0), (-1, header_rows - 1), colors.white),
            ("FONTNAME", (0, 0), (-1, header_rows - 1), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
    )


def generate_pdf(
    result: AnalysisResult,
    output_path: str | Path,
    original_image_path: str | Path | None = None,
    overlay_image_path: str | Path | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=_PAGE_MARGIN,
        rightMargin=_PAGE_MARGIN,
        topMargin=_PAGE_MARGIN,
        bottomMargin=_PAGE_MARGIN,
    )

    story = [
        Paragraph("Concrete Crack Analysis Report", styles["Title"]),
        Paragraph(f"Image: {result.image_filename}", styles["Normal"]),
        Paragraph(f"Analyzed at: {result.analyzed_at.isoformat()}", styles["Normal"]),
        Spacer(1, 6 * mm),
        Paragraph("Summary", styles["Heading2"]),
    ]

    summary_data = [[metric.replace("_", " ").title(), str(value)] for metric, value in summary_rows(result)]
    summary_table = Table(summary_data, colWidths=[70 * mm, 90 * mm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 6 * mm))

    story.append(Paragraph("Classification Breakdown", styles["Heading2"]))
    class_data = [["Classification", "Count"]] + [
        [classification.title(), str(count)] for classification, count in classification_rows(result)
    ]
    class_table = Table(class_data, colWidths=[70 * mm, 40 * mm])
    class_table.setStyle(_header_table_style())
    story.append(class_table)
    story.append(Spacer(1, 6 * mm))

    if original_image_path is not None or overlay_image_path is not None:
        story.append(Paragraph("Images", styles["Heading2"]))
        max_w, max_h = 80 * mm, 80 * mm
        if original_image_path is not None:
            story.append(Paragraph("Original", styles["Normal"]))
            story.append(_fit_image(original_image_path, max_w, max_h))
            story.append(Spacer(1, 4 * mm))
        if overlay_image_path is not None:
            story.append(Paragraph("Crack Overlay", styles["Normal"]))
            story.append(_fit_image(overlay_image_path, max_w, max_h))
        story.append(Spacer(1, 6 * mm))

    story.append(Paragraph("Detected Cracks", styles["Heading2"]))
    crack_header = ["ID", "Class", "Length", "Avg Width", "Max Width", "Orientation", "BBox (x,y,w,h)"]
    crack_data = [crack_header]
    for crack in result.cracks:
        crack_data.append(
            [
                str(crack.id),
                crack.classification.title(),
                _format_length(crack.length_px, crack.length_mm),
                _format_width(crack.average_width_px, crack.average_width_mm),
                _format_width(crack.max_width_px, crack.max_width_mm),
                f"{crack.orientation_deg:.1f} deg",
                f"{crack.bbox[0]},{crack.bbox[1]},{crack.bbox[2]},{crack.bbox[3]}",
            ]
        )
    crack_table = Table(crack_data, repeatRows=1)
    crack_table.setStyle(_header_table_style())
    story.append(crack_table)

    doc.build(story)
    return output_path
