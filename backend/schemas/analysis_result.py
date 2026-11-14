"""Canonical data contract for a completed crack analysis.

This is the single source of truth for what an analysis produces — the
inference/measurement pipeline (backend/inference/, backend/measurement/)
populates it, and everything downstream (API responses, the React dashboard,
report generation in backend/reports/) consumes it. Keeping one schema means
those pieces can be built and tested independently without drifting apart.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

CrackClass = Literal["microcrack", "hairline", "fine", "macro"]


class Calibration(BaseModel):
    px_per_mm: float | None = None  # None means uncalibrated — measurements are pixel-only


class OrientationStats(BaseModel):
    mean_angle_deg: float
    std_angle_deg: float


class DetectedCrack(BaseModel):
    id: int
    length_px: float
    length_mm: float | None
    average_width_px: float
    average_width_mm: float | None
    max_width_px: float
    max_width_mm: float | None
    classification: CrackClass
    area_px: int
    bbox: tuple[int, int, int, int]  # x, y, width, height
    orientation_deg: float


class AnalysisResult(BaseModel):
    image_filename: str
    analyzed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    inference_time_ms: float
    model_confidence: float  # mean predicted probability over crack pixels

    calibration: Calibration

    crack_count: int
    total_length_px: float
    total_length_mm: float | None
    average_width_px: float
    average_width_mm: float | None
    max_width_px: float
    max_width_mm: float | None
    crack_density_per_mm2: float | None  # crack_count / image area in mm^2, None if uncalibrated
    coverage_percentage: float  # crack pixels / total pixels * 100
    largest_crack_length_px: float
    branch_count: int
    orientation_stats: OrientationStats

    classification_counts: dict[CrackClass, int]
    cracks: list[DetectedCrack]

    image_width_px: int
    image_height_px: int
