"""End-to-end integration test: real trained ONNX model + real image from the
manifest, through the full analysis pipeline. Skipped (not faked) if the
trained model hasn't been placed in models/onnx/ yet.
"""
from pathlib import Path

import cv2
import pytest

from backend.inference.model_loader import DEFAULT_CONFIG_PATH, DEFAULT_MODEL_PATH, CrackSegmentationModel
from backend.inference.pipeline import CrackAnalysisPipeline, load_image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "datasets" / "manifests" / "manifest.csv"

pytestmark = pytest.mark.skipif(
    not (DEFAULT_MODEL_PATH.exists() and DEFAULT_CONFIG_PATH.exists()),
    reason="trained model not present yet — see docs/training_guide.md",
)


@pytest.fixture(scope="module")
def pipeline():
    return CrackAnalysisPipeline()


@pytest.fixture(scope="module")
def sample_image_paths():
    import csv
    import random

    try:
        with open(MANIFEST_PATH, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] in {"test", "hairline_val"}]
        existing = [r for r in rows if (PROJECT_ROOT / r["image_path"]).exists()]
        if existing:
            return random.Random(0).sample(existing, min(5, len(existing)))
    except Exception:
        pass
    samples = list((PROJECT_ROOT / "reports" / "samples").glob("*.png"))
    samples.append(PROJECT_ROOT / "reports" / "samples" / "sample_deliverable" / "01_original.png")
    return [{"image_path": str(p.relative_to(PROJECT_ROOT))} for p in samples if p.exists()]


def test_model_loads_without_error():
    model = CrackSegmentationModel()
    assert model.image_size > 0
    assert model.preprocessing_pipeline


def test_pipeline_runs_on_real_images_and_produces_sane_output(pipeline, sample_image_paths):
    for row in sample_image_paths:
        image = load_image(PROJECT_ROOT / row["image_path"])
        result, inference, cleaned_mask = pipeline.analyze(image, image_filename=Path(row["image_path"]).name)

        assert result.image_width_px == image.shape[1]
        assert result.image_height_px == image.shape[0]
        assert result.inference_time_ms > 0
        assert 0.0 <= result.model_confidence <= 1.0
        assert result.crack_count == len(result.cracks)
        assert 0.0 <= result.coverage_percentage <= 100.0
        assert cleaned_mask.shape == (image.shape[0], image.shape[1])
        for crack in result.cracks:
            assert crack.classification in {"microcrack", "hairline", "fine", "macro"}
            assert crack.length_px > 0
            assert crack.average_width_px > 0


def test_pipeline_inference_time_is_reasonable_for_offline_desktop_use(pipeline, sample_image_paths):
    # Not a strict correctness check, just confirms the CPU inference path is
    # actually fast enough for the "upload and wait a few seconds" UX this
    # project targets, on this machine's hardware.
    row = sample_image_paths[0]
    image = load_image(PROJECT_ROOT / row["image_path"])
    result, _, _ = pipeline.analyze(image, image_filename="timing_test.jpg")
    assert result.inference_time_ms < 10_000, f"inference took {result.inference_time_ms:.0f}ms, too slow for interactive use"


def test_pipeline_with_calibration_produces_mm_measurements(pipeline, sample_image_paths):
    row = sample_image_paths[0]
    image = load_image(PROJECT_ROOT / row["image_path"])
    result, _, _ = pipeline.analyze(image, image_filename="calibrated_test.jpg", px_per_mm=10.0)
    assert result.calibration.px_per_mm == 10.0
    if result.crack_count > 0:
        assert result.total_length_mm is not None
        assert result.average_width_mm is not None
        assert abs(result.total_length_mm - result.total_length_px / 10.0) < 1e-6


def test_pipeline_without_calibration_leaves_mm_fields_none(pipeline, sample_image_paths):
    row = sample_image_paths[1 % len(sample_image_paths)]
    image = load_image(PROJECT_ROOT / row["image_path"])
    result, _, _ = pipeline.analyze(image, image_filename="uncalibrated_test.jpg", px_per_mm=None)
    assert result.calibration.px_per_mm is None
    assert result.total_length_mm is None
    assert result.average_width_mm is None
    for crack in result.cracks:
        assert crack.length_mm is None
