import csv
import io
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook

from backend.reports import export_png, generate_csv, generate_excel, generate_pdf
from backend.reports._common import CRACK_FIELD_NAMES
from backend.schemas.analysis_result import AnalysisResult, Calibration, DetectedCrack, OrientationStats

# Synthetic-but-structurally-valid fixture data. px_per_mm=10 throughout so
# every *_mm field below is the corresponding *_px field divided by 10 —
# these are fabricated fixture numbers for exercising the report generators,
# not claimed real measurements from an actual analysis.
_CRACKS = [
    DetectedCrack(
        id=1,
        length_px=120.5,
        length_mm=12.05,
        average_width_px=2.1,
        average_width_mm=0.21,
        max_width_px=3.4,
        max_width_mm=0.34,
        classification="hairline",
        area_px=250,
        bbox=(10, 10, 100, 5),
        orientation_deg=15.0,
    ),
    DetectedCrack(
        id=2,
        length_px=340.0,
        length_mm=34.0,
        average_width_px=8.5,
        average_width_mm=0.85,
        max_width_px=12.0,
        max_width_mm=1.2,
        classification="fine",
        area_px=1200,
        bbox=(50, 60, 200, 10),
        orientation_deg=92.3,
    ),
    DetectedCrack(
        id=3,
        length_px=80.0,
        length_mm=8.0,
        average_width_px=0.9,
        average_width_mm=0.09,
        max_width_px=1.5,
        max_width_mm=0.15,
        classification="microcrack",
        area_px=60,
        bbox=(5, 5, 20, 4),
        orientation_deg=-10.0,
    ),
]


@pytest.fixture
def analysis_result() -> AnalysisResult:
    return AnalysisResult(
        image_filename="test_crack_image.jpg",
        analyzed_at=datetime(2026, 1, 15, 10, 30, 0),
        inference_time_ms=45.2,
        model_confidence=0.87,
        calibration=Calibration(px_per_mm=10.0),
        crack_count=3,
        total_length_px=540.5,
        total_length_mm=54.05,
        average_width_px=3.8333,
        average_width_mm=0.38333,
        max_width_px=12.0,
        max_width_mm=1.2,
        crack_density_per_mm2=0.000382,
        coverage_percentage=0.192,
        largest_crack_length_px=340.0,
        branch_count=1,
        orientation_stats=OrientationStats(mean_angle_deg=32.43, std_angle_deg=43.55),
        classification_counts={"microcrack": 1, "hairline": 1, "fine": 1, "macro": 0},
        cracks=_CRACKS,
        image_width_px=1024,
        image_height_px=768,
    )


@pytest.fixture
def uncalibrated_result(analysis_result: AnalysisResult) -> AnalysisResult:
    # No px_per_mm reference available -> every *_mm field is None, exercising
    # the "gracefully handle missing calibration" path in each report.
    data = analysis_result.model_dump()
    data["calibration"]["px_per_mm"] = None
    data["total_length_mm"] = None
    data["average_width_mm"] = None
    data["max_width_mm"] = None
    data["crack_density_per_mm2"] = None
    for crack in data["cracks"]:
        crack["length_mm"] = None
        crack["average_width_mm"] = None
        crack["max_width_mm"] = None
    return AnalysisResult.model_validate(data)


def _synthetic_bgr_image(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)


# --- CSV --------------------------------------------------------------


def test_generate_csv_writes_summary_and_crack_rows(tmp_path: Path, analysis_result: AnalysisResult):
    out = generate_csv(analysis_result, tmp_path / "report.csv")

    assert out.exists()
    assert out.stat().st_size > 0

    with out.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    header_idx = rows.index(CRACK_FIELD_NAMES)
    summary_rows = rows[1:header_idx]
    summary = {row[0]: row[1] for row in summary_rows if row}

    assert summary["crack_count"] == "3"
    assert summary["classification_hairline"] == "1"
    assert summary["classification_macro"] == "0"
    assert summary["px_per_mm"] == "10.0"

    crack_csv_text = "\n".join(",".join(r) for r in rows[header_idx:])
    crack_records = list(csv.DictReader(io.StringIO(crack_csv_text)))

    assert len(crack_records) == 3
    assert crack_records[0]["classification"] == "hairline"
    assert crack_records[1]["id"] == "2"
    assert float(crack_records[2]["length_mm"]) == pytest.approx(8.0)
    assert crack_records[0]["bbox_width"] == "100"


def test_generate_csv_handles_uncalibrated_result(tmp_path: Path, uncalibrated_result: AnalysisResult):
    out = generate_csv(uncalibrated_result, tmp_path / "uncal.csv")
    text = out.read_text(encoding="utf-8")
    assert "uncalibrated" in text


# --- Excel --------------------------------------------------------------


def test_generate_excel_has_expected_sheets_and_values(tmp_path: Path, analysis_result: AnalysisResult):
    out = generate_excel(analysis_result, tmp_path / "report.xlsx")

    assert out.exists()
    assert out.stat().st_size > 0

    wb = load_workbook(out)
    assert wb.sheetnames == ["Summary", "Detected Cracks"]

    summary_ws = wb["Summary"]
    assert summary_ws["A1"].value == "Metric"
    assert summary_ws["A1"].font.bold is True
    assert summary_ws.freeze_panes == "A2"

    summary_values = {row[0].value: row[1].value for row in summary_ws.iter_rows(min_row=2) if row[0].value}
    assert summary_values["crack_count"] == 3
    assert summary_values["image_filename"] == "test_crack_image.jpg"

    cracks_ws = wb["Detected Cracks"]
    assert cracks_ws.max_row == 4  # header + 3 cracks
    assert cracks_ws["A1"].value == "Id"
    assert cracks_ws.cell(row=2, column=2).value == "hairline"
    assert cracks_ws.cell(row=3, column=1).value == 2


# --- PDF --------------------------------------------------------------


def test_generate_pdf_without_images(tmp_path: Path, analysis_result: AnalysisResult):
    out = generate_pdf(analysis_result, tmp_path / "report_no_images.pdf")

    assert out.exists()
    data = out.read_bytes()
    assert data[:4] == b"%PDF"
    assert len(data) > 1000


def test_generate_pdf_with_images(tmp_path: Path, analysis_result: AnalysisResult):
    original_path = tmp_path / "original.png"
    overlay_path = tmp_path / "overlay.png"
    cv2.imwrite(str(original_path), _synthetic_bgr_image(seed=1))
    cv2.imwrite(str(overlay_path), _synthetic_bgr_image(seed=2))

    out = generate_pdf(
        analysis_result,
        tmp_path / "report_with_images.pdf",
        original_image_path=original_path,
        overlay_image_path=overlay_path,
    )

    assert out.exists()
    data = out.read_bytes()
    assert data[:4] == b"%PDF"

    without_images = generate_pdf(analysis_result, tmp_path / "report_no_images_2.pdf")
    assert out.stat().st_size > without_images.stat().st_size


def test_generate_pdf_handles_uncalibrated_result(tmp_path: Path, uncalibrated_result: AnalysisResult):
    out = generate_pdf(uncalibrated_result, tmp_path / "uncal.pdf")
    assert out.read_bytes()[:4] == b"%PDF"


# --- PNG export --------------------------------------------------------------


def test_export_png_roundtrips_bgr_color_image(tmp_path: Path):
    image = _synthetic_bgr_image(seed=3)
    out = export_png(image, tmp_path / "color.png")

    assert out.exists()
    loaded = cv2.imread(str(out), cv2.IMREAD_COLOR)
    assert loaded.shape == image.shape
    assert np.array_equal(loaded, image)


def test_export_png_roundtrips_grayscale_mask(tmp_path: Path):
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[10:20, 5:40] = 255
    out = export_png(mask, tmp_path / "mask.png")

    loaded = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
    assert loaded.shape == mask.shape
    assert np.array_equal(loaded, mask)


def test_export_png_converts_rgb_input_to_bgr(tmp_path: Path):
    # Distinct per-channel values so a missed/incorrect conversion is caught.
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[..., 0] = 10   # R
    rgb[..., 1] = 120  # G
    rgb[..., 2] = 230  # B

    out = export_png(rgb, tmp_path / "rgb.png", input_is_bgr=False)

    loaded_bgr = cv2.imread(str(out), cv2.IMREAD_COLOR)
    loaded_rgb = cv2.cvtColor(loaded_bgr, cv2.COLOR_BGR2RGB)
    assert np.array_equal(loaded_rgb, rgb)


def test_export_png_creates_parent_directories(tmp_path: Path):
    nested = tmp_path / "nested" / "dir" / "out.png"
    out = export_png(_synthetic_bgr_image(), nested)
    assert out.exists()
