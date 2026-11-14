import numpy as np
import pytest

from backend.measurement.postprocessing import (
    analyze_skeleton_topology,
    distance_transform,
    fill_small_holes,
    morphological_close,
    morphological_open,
    postprocess_mask,
    remove_small_components,
    skeletonize_mask,
)


def _straight_line_mask(length=200, width=6, size=256):
    mask = np.zeros((size, size), dtype=np.uint8)
    y0 = size // 2
    mask[y0 - width // 2 : y0 + width // 2, 20 : 20 + length] = 1
    return mask


def test_morphological_close_bridges_small_gap():
    mask = _straight_line_mask()
    # cut a 2px gap in the middle of the line
    mask[:, 100:102] = 0
    closed = morphological_close(mask, kernel_size=5)
    assert closed[:, 100:102].sum() > 0, "close should have bridged the gap"


def test_morphological_close_kernel_zero_is_noop():
    mask = _straight_line_mask()
    assert np.array_equal(morphological_close(mask, kernel_size=0), mask)


def test_remove_small_components_drops_noise_keeps_real_object():
    mask = _straight_line_mask()
    mask[10, 10] = 1  # isolated 1px noise speck, far from the line
    cleaned = remove_small_components(mask, min_size_px=20)
    assert cleaned[10, 10] == 0, "noise speck should be removed"
    assert cleaned[128, 100] == 1, "real line should survive"


def test_fill_small_holes_fills_interior_gap_not_exterior():
    mask = np.ones((50, 50), dtype=np.uint8)
    mask[20:25, 20:25] = 0  # small enclosed hole
    filled = fill_small_holes(mask, max_hole_size_px=100)
    assert filled[22, 22] == 1


def test_postprocess_mask_end_to_end_preserves_a_real_line():
    mask = _straight_line_mask()
    mask[:, 100:102] = 0  # gap
    mask[5, 5] = 1  # noise
    cleaned = postprocess_mask(mask, close_kernel_size=5, min_component_size_px=20)
    assert cleaned[5, 5] == 0
    assert cleaned[:, 100:102].sum() > 0
    assert cleaned[128, 30] == 1


def test_skeletonize_straight_line_is_centered_and_thin():
    mask = _straight_line_mask(length=200, width=8)
    skeleton = skeletonize_mask(mask)
    ys, xs = np.nonzero(skeleton)
    # skeleton of a horizontal bar should sit at the vertical center (row 128)
    assert set(ys.tolist()) <= {127, 128}
    # every column in the bar's span should have exactly one skeleton pixel (thin)
    for x in range(30, 200):
        col_count = (xs == x).sum()
        assert col_count <= 1, f"column {x} has {col_count} skeleton pixels, expected <=1"


def test_distance_transform_matches_known_half_width():
    width = 10
    mask = _straight_line_mask(length=200, width=width, size=256)
    dist = distance_transform(mask)
    y0 = 128
    # at the centerline of a `width`-px-wide bar, distance to background
    # should be close to width/2 (exact for an infinite bar; edge effects
    # only matter near the bar's own endpoints).
    center_distance = dist[y0, 100]
    assert abs(center_distance - width / 2) < 1.5


def test_analyze_skeleton_topology_straight_line_has_two_endpoints_no_branches():
    mask = _straight_line_mask()
    skeleton = skeletonize_mask(mask)
    topo = analyze_skeleton_topology(skeleton)
    assert topo.branch_point_count == 0
    assert topo.endpoints.sum() == 2


def test_analyze_skeleton_topology_t_junction_has_branch_point():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[50, 10:90] = 1  # horizontal bar
    mask[10:50, 50] = 1  # vertical bar meeting it -> T junction
    skeleton = skeletonize_mask(mask)
    topo = analyze_skeleton_topology(skeleton)
    assert topo.branch_point_count >= 1
