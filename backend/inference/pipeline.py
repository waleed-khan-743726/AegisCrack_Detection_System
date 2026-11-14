"""End-to-end analysis pipeline: image in, AnalysisResult out. Wires together
the ONNX model, mask post-processing, measurement engine, and classifier —
each independently testable, combined here into the single entrypoint the
API layer calls.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.inference.model_loader import CrackSegmentationModel, InferenceOutput
from backend.measurement.classification import CrackClassifier
from backend.measurement.measurements import MeasurementSummary, measure_cracks
from backend.measurement.postprocessing import postprocess_mask
from backend.schemas.analysis_result import (
    AnalysisResult,
    Calibration,
    DetectedCrack,
    OrientationStats,
)


class CrackAnalysisPipeline:
    def __init__(self, model: CrackSegmentationModel | None = None, classifier: CrackClassifier | None = None) -> None:
        self.model = model or CrackSegmentationModel()
        self.classifier = classifier or CrackClassifier()

    def analyze(
        self,
        image_bgr: np.ndarray,
        image_filename: str,
        px_per_mm: float | None = None,
    ) -> tuple[AnalysisResult, InferenceOutput, np.ndarray]:
        """Returns (result, raw_inference_output, cleaned_binary_mask) — the
        caller (API layer) needs the raw mask/probability map too, to render
        overlays/heatmaps, not just the summary statistics."""
        inference = self.model.predict(image_bgr)
        cleaned_mask = postprocess_mask(inference.binary_mask)
        summary = measure_cracks(cleaned_mask)

        result = self.build_result(
            image_bgr, image_filename, summary, px_per_mm,
            inference_time_ms=inference.inference_time_ms, confidence=inference.confidence,
        )
        return result, inference, cleaned_mask

    def build_result(
        self,
        image_bgr: np.ndarray,
        image_filename: str,
        summary: MeasurementSummary,
        px_per_mm: float | None,
        inference_time_ms: float,
        confidence: float,
    ) -> AnalysisResult:
        """Builds an AnalysisResult from an already-computed measurement
        summary. Public (unlike the rest of the assembly logic) specifically
        so callers can recompute a result from a cached mask — e.g. the API's
        recalibrate endpoint — without re-running the model."""
        return self._build_result(image_bgr, image_filename, summary, px_per_mm, inference_time_ms, confidence)

    def _to_mm(self, value_px: float, px_per_mm: float | None) -> float | None:
        if px_per_mm is None or px_per_mm <= 0:
            return None
        return value_px / px_per_mm

    def _build_result(
        self,
        image_bgr: np.ndarray,
        image_filename: str,
        summary: MeasurementSummary,
        px_per_mm: float | None,
        inference_time_ms: float,
        confidence: float,
    ) -> AnalysisResult:
        height, width = image_bgr.shape[:2]

        classification_counts = {"microcrack": 0, "hairline": 0, "fine": 0, "macro": 0}
        detected_cracks: list[DetectedCrack] = []
        for crack in summary.cracks:
            crack_class = self.classifier.classify(crack.average_width_px, px_per_mm)
            classification_counts[crack_class] += 1
            detected_cracks.append(
                DetectedCrack(
                    id=crack.id,
                    length_px=crack.length_px,
                    length_mm=self._to_mm(crack.length_px, px_per_mm),
                    average_width_px=crack.average_width_px,
                    average_width_mm=self._to_mm(crack.average_width_px, px_per_mm),
                    max_width_px=crack.max_width_px,
                    max_width_mm=self._to_mm(crack.max_width_px, px_per_mm),
                    classification=crack_class,
                    area_px=crack.area_px,
                    bbox=crack.bbox,
                    orientation_deg=crack.orientation_deg,
                )
            )

        density_per_mm2 = None
        if px_per_mm is not None and px_per_mm > 0 and summary.crack_count > 0:
            area_mm2 = (width * height) / (px_per_mm**2)
            density_per_mm2 = summary.crack_count / area_mm2 if area_mm2 > 0 else None

        return AnalysisResult(
            image_filename=image_filename,
            inference_time_ms=inference_time_ms,
            model_confidence=confidence,
            calibration=Calibration(px_per_mm=px_per_mm),
            crack_count=summary.crack_count,
            total_length_px=summary.total_length_px,
            total_length_mm=self._to_mm(summary.total_length_px, px_per_mm),
            average_width_px=summary.average_width_px,
            average_width_mm=self._to_mm(summary.average_width_px, px_per_mm),
            max_width_px=summary.max_width_px,
            max_width_mm=self._to_mm(summary.max_width_px, px_per_mm),
            crack_density_per_mm2=density_per_mm2,
            coverage_percentage=summary.coverage_percentage,
            largest_crack_length_px=summary.largest_crack_length_px,
            branch_count=summary.branch_count,
            orientation_stats=OrientationStats(
                mean_angle_deg=summary.orientation_mean_deg,
                std_angle_deg=summary.orientation_std_deg,
            ),
            classification_counts=classification_counts,
            cracks=detected_cracks,
            image_width_px=width,
            image_height_px=height,
        )


def load_image(path: str | Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image
