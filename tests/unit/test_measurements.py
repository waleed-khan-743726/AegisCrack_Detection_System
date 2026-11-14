"""Validates the measurement engine against synthetic shapes of KNOWN
geometry — this is the load-bearing correctness check for length/width
measurement, not just shape/dtype checks. If these fail, the numbers this
system reports to a user would be wrong.
"""
import cv2
import numpy as np
import pytest

from backend.measurement.measurements import (
    MeasurementSummary,
    measure_cracks,
    orientation_degrees,
    skeleton_length_px,
)
from backend.measurement.postprocessing import skeletonize_mask


def _horizontal_bar(length=200, width=8, size=256, x_start=20, y_center=128):
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[y_center - width // 2 : y_center + width // 2, x_start : x_start + length] = 1
    return mask


def _vertical_bar(length=200, width=8, size=256, y_start=20, x_center=128):
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[y_start : y_start + length, x_center - width // 2 : x_center + width // 2] = 1
    return mask


def _diagonal_line(length=150, width=3, size=256):
    mask = np.zeros((size, size), dtype=np.uint8)
    for t in range(length):
        y, x = 30 + t, 30 + t
        mask[max(0, y - width // 2) : y + width // 2 + 1, max(0, x - width // 2) : x + width // 2 + 1] = 1
    return mask


# ---------------------------------------------------------------------------
# skeleton_length_px
# ---------------------------------------------------------------------------

def test_skeleton_length_horizontal_bar_matches_known_length():
    # A rectangle's skeleton falls a bit short of the true length at each
    # blunt end (~width/2 * 0.7 per end here) — the medial axis of a flat
    # end-cap meets it diagonally rather than reaching the corner, which is
    # correct skeletonization behavior, not a bug in the length counter.
    # Real crack photos taper naturally at their tips rather than ending in
    # a hard rectangular cut, so this effect is much smaller in practice;
    # 5% relative tolerance reflects the true precision on this synthetic
    # worst case (a deliberately blunt-ended bar), not real-world accuracy.
    mask = _horizontal_bar(length=200, width=8)
    skeleton = skeletonize_mask(mask)
    length = skeleton_length_px(skeleton)
    assert abs(length - 200) / 200 < 0.05, f"expected ~200px, got {length}"


def test_skeleton_length_vertical_bar_matches_known_length():
    mask = _vertical_bar(length=150, width=6)
    skeleton = skeletonize_mask(mask)
    length = skeleton_length_px(skeleton)
    assert abs(length - 150) / 150 < 0.05, f"expected ~150px, got {length}"


def test_skeleton_length_diagonal_line_matches_known_length():
    # a diagonal of `length` steps at 45 degrees has true length ~ length*sqrt(2)
    mask = _diagonal_line(length=150, width=3)
    skeleton = skeletonize_mask(mask)
    length = skeleton_length_px(skeleton)
    expected = 150 * (2**0.5)
    assert abs(length - expected) / expected < 0.1, f"expected ~{expected:.1f}px, got {length}"


def test_skeleton_length_empty_mask_is_zero():
    skeleton = np.zeros((50, 50), dtype=np.uint8)
    assert skeleton_length_px(skeleton) == 0.0


# ---------------------------------------------------------------------------
# orientation_degrees
# ---------------------------------------------------------------------------

def test_orientation_horizontal_line_is_zero_degrees():
    coords = np.array([[10, x] for x in range(0, 100)])  # constant row, varying col
    angle = orientation_degrees(coords)
    assert min(angle, 180 - angle) < 2.0, f"expected ~0 deg, got {angle}"


def test_orientation_vertical_line_is_90_degrees():
    coords = np.array([[y, 10] for y in range(0, 100)])  # constant col, varying row
    angle = orientation_degrees(coords)
    assert abs(angle - 90) < 2.0, f"expected ~90 deg, got {angle}"


def test_orientation_45_degree_line():
    coords = np.array([[t, t] for t in range(0, 100)])
    angle = orientation_degrees(coords)
    assert abs(angle - 45) < 2.0, f"expected ~45 deg, got {angle}"


# ---------------------------------------------------------------------------
# measure_cracks — full pipeline against known geometry
# ---------------------------------------------------------------------------

def test_measure_cracks_single_bar_length_and_width():
    mask = _horizontal_bar(length=200, width=10)
    summary = measure_cracks(mask)
    assert summary.crack_count == 1
    crack = summary.cracks[0]
    assert abs(crack.length_px - 200) / 200 < 0.05  # see blunt-endcap note above
    # distance-transform width at a bar's centerline is exact for straight
    # sections; allow small tolerance for endpoint effects.
    assert abs(crack.average_width_px - 10) < 2.0
    assert abs(crack.max_width_px - 10) < 2.5


def test_measure_cracks_counts_multiple_disjoint_cracks():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[50:56, 20:120] = 1  # bar 1
    mask[150:156, 20:170] = 1  # bar 2, far away — must not merge with bar 1
    summary = measure_cracks(mask)
    assert summary.crack_count == 2


def test_measure_cracks_coverage_percentage_matches_known_fraction():
    size = 200
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[0:10, 0:100] = 1  # exactly 1000 px out of 40000 = 2.5%
    summary = measure_cracks(mask)
    assert abs(summary.coverage_percentage - 2.5) < 0.05


def test_measure_cracks_empty_mask_returns_zeroed_summary():
    mask = np.zeros((100, 100), dtype=np.uint8)
    summary = measure_cracks(mask)
    assert summary.crack_count == 0
    assert summary.total_length_px == 0.0
    assert summary.average_width_px == 0.0
    assert summary.cracks == []


def test_measure_cracks_largest_crack_is_correctly_identified():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[50:54, 20:70] = 1  # short bar, length ~50
    mask[150:154, 20:220] = 1  # long bar, length ~200
    summary = measure_cracks(mask)
    assert summary.crack_count == 2
    assert summary.largest_crack_length_px > 150


def test_measure_cracks_bbox_matches_known_bounds():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[40:46, 30:130] = 1  # x=30, y=40, w=100, h=6
    summary = measure_cracks(mask)
    x, y, w, h = summary.cracks[0].bbox
    assert (x, y, w, h) == (30, 40, 100, 6)


def test_measure_cracks_width_scales_with_known_bar_width():
    # a wider bar must measure as wider — monotonicity sanity check using
    # otherwise-identical geometry.
    thin = measure_cracks(_horizontal_bar(length=150, width=4))
    thick = measure_cracks(_horizontal_bar(length=150, width=16))
    assert thick.average_width_px > thin.average_width_px
