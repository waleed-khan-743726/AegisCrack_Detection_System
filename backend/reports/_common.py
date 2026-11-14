"""Shared formatting helpers for the report generators in this package.

Not part of the public API (see __init__.py for what's exported) — just
avoids repeating the same field layout across csv_report/excel_report/
pdf_report.
"""
from __future__ import annotations

from backend.schemas.analysis_result import AnalysisResult, DetectedCrack

CRACK_FIELD_NAMES = [
    "id",
    "classification",
    "length_px",
    "length_mm",
    "average_width_px",
    "average_width_mm",
    "max_width_px",
    "max_width_mm",
    "area_px",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "orientation_deg",
]

CLASSIFICATION_ORDER = ["microcrack", "hairline", "fine", "macro"]


def _round(value: object, ndigits: int = 3) -> object:
    """Rounds floats for display (raw values carry ~15 significant digits of
    floating-point noise that has no business appearing in an inspection
    report); leaves every other type untouched."""
    return round(value, ndigits) if isinstance(value, float) else value


def crack_row(crack: DetectedCrack) -> list:
    bbox_x, bbox_y, bbox_w, bbox_h = crack.bbox
    return [
        crack.id,
        crack.classification,
        _round(crack.length_px),
        _round(crack.length_mm),
        _round(crack.average_width_px),
        _round(crack.average_width_mm),
        _round(crack.max_width_px),
        _round(crack.max_width_mm),
        crack.area_px,
        bbox_x,
        bbox_y,
        bbox_w,
        bbox_h,
        _round(crack.orientation_deg, 1),
    ]


def summary_rows(result: AnalysisResult) -> list[tuple[str, object]]:
    px_per_mm = result.calibration.px_per_mm
    return [
        ("image_filename", result.image_filename),
        ("analyzed_at", result.analyzed_at.isoformat()),
        ("inference_time_ms", _round(result.inference_time_ms, 1)),
        ("model_confidence", _round(result.model_confidence, 4)),
        ("px_per_mm", px_per_mm if px_per_mm is not None else "uncalibrated"),
        ("image_width_px", result.image_width_px),
        ("image_height_px", result.image_height_px),
        ("crack_count", result.crack_count),
        ("total_length_px", _round(result.total_length_px)),
        ("total_length_mm", _round(result.total_length_mm)),
        ("average_width_px", _round(result.average_width_px)),
        ("average_width_mm", _round(result.average_width_mm)),
        ("max_width_px", _round(result.max_width_px)),
        ("max_width_mm", _round(result.max_width_mm)),
        ("crack_density_per_mm2", _round(result.crack_density_per_mm2, 6)),
        ("coverage_percentage", _round(result.coverage_percentage, 3)),
        ("largest_crack_length_px", _round(result.largest_crack_length_px)),
        ("branch_count", result.branch_count),
        ("mean_angle_deg", _round(result.orientation_stats.mean_angle_deg, 1)),
        ("std_angle_deg", _round(result.orientation_stats.std_angle_deg, 1)),
    ]


def classification_rows(result: AnalysisResult) -> list[tuple[str, int]]:
    return [(name, result.classification_counts.get(name, 0)) for name in CLASSIFICATION_ORDER]
