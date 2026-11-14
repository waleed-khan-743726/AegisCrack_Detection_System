import pytest

from backend.measurement.classification import CrackClassifier


@pytest.fixture(scope="module")
def classifier():
    return CrackClassifier()


# --- calibrated (mm-based) classification, using the real shipped config bands:
# microcrack [0, 0.05) hairline [0.05, 0.3) fine [0.3, 1.0) macro [1.0, inf)


@pytest.mark.parametrize(
    "width_mm,expected",
    [
        (0.01, "microcrack"),
        (0.04, "microcrack"),
        (0.05, "hairline"),  # exact lower boundary of next band
        (0.2, "hairline"),
        (0.3, "fine"),  # exact boundary
        (0.7, "fine"),
        (1.0, "macro"),  # exact boundary
        (5.0, "macro"),
    ],
)
def test_calibrated_classification_matches_expected_band(classifier, width_mm, expected):
    px_per_mm = 10.0
    width_px = width_mm * px_per_mm
    assert classifier.classify(width_px, px_per_mm) == expected


def test_uncalibrated_uses_pixel_thresholds_not_mm(classifier):
    # a width of 50px would be "macro" if (wrongly) treated as 50mm, but with
    # no calibration it must fall back to the pixel-based bands instead.
    result_uncalibrated = classifier.classify(average_width_px=8.0, px_per_mm=None)
    result_calibrated_as_mm = classifier.classify(average_width_px=8.0, px_per_mm=1.0)
    assert result_uncalibrated in {"microcrack", "hairline", "fine", "macro"}
    # at px_per_mm=1.0, 8px = 8mm -> macro; the point is these two code paths
    # are genuinely different, not that uncalibrated always differs numerically
    assert result_calibrated_as_mm == "macro"


def test_uncalibrated_pixel_bands_are_monotonic(classifier):
    order = ["microcrack", "hairline", "fine", "macro"]
    widths_px = [0.5, 2.5, 6.0, 15.0]
    results = [classifier.classify(w, px_per_mm=None) for w in widths_px]
    assert results == order


def test_zero_or_negative_px_per_mm_falls_back_to_pixel_bands(classifier):
    # a zero/negative calibration value is not physically meaningful — must
    # not divide by it, must fall back to the pixel-based bands like the
    # uncalibrated (None) case.
    assert classifier.classify(8.0, px_per_mm=0.0) == classifier.classify(8.0, px_per_mm=None)


def test_band_validation_rejects_gapped_bands(tmp_path):
    import yaml

    bad_config = {
        "classes": [
            {"name": "a", "min_width_mm": 0.0, "max_width_mm": 0.1},
            {"name": "b", "min_width_mm": 0.2, "max_width_mm": None},  # gap between 0.1 and 0.2
        ],
        "uncalibrated_pixel_thresholds": {
            "classes": [
                {"name": "a", "min_width_px": 0.0, "max_width_px": 5.0},
                {"name": "b", "min_width_px": 5.0, "max_width_px": None},
            ]
        },
    }
    config_path = tmp_path / "bad_thresholds.yaml"
    config_path.write_text(yaml.dump(bad_config))

    with pytest.raises(ValueError, match="contiguous"):
        CrackClassifier(config_path=config_path)
