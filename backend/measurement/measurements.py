"""Crack measurement engine: turns a cleaned binary mask into real geometric
measurements (length, width, count, density, orientation, branching) — no
model/AI involved here, just deterministic geometry over the segmentation
mask produced upstream.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from backend.measurement.postprocessing import (
    analyze_skeleton_topology,
    distance_transform,
    skeletonize_mask,
)

# Chain-code-style edge directions for skeleton length: only "forward"
# directions are checked so each edge between two adjacent skeleton pixels is
# counted exactly once (checking all 8 neighbours would double-count every
# edge, once from each endpoint).
_ORTHOGONAL_STEPS = [(0, 1), (1, 0)]
_DIAGONAL_STEPS = [(1, 1), (1, -1)]
_SQRT2 = 2.0**0.5


def skeleton_length_px(skeleton: np.ndarray) -> float:
    """Chain-code length estimate: sum of edge lengths between 8-connected
    adjacent skeleton pixels (orthogonal edges = 1px, diagonal edges =
    sqrt(2)px). Standard approach for estimating the length of a thin,
    pixel-connected structure without needing to trace an explicit path."""
    ys, xs = np.nonzero(skeleton)
    if len(ys) == 0:
        return 0.0
    coords = set(zip(ys.tolist(), xs.tolist()))
    length = 0.0
    for y, x in coords:
        for dy, dx in _ORTHOGONAL_STEPS:
            if (y + dy, x + dx) in coords:
                length += 1.0
        for dy, dx in _DIAGONAL_STEPS:
            if (y + dy, x + dx) in coords:
                length += _SQRT2
    return length


def orientation_degrees(point_coords: np.ndarray) -> float:
    """Principal-axis orientation of a set of (row, col) points, in degrees,
    0-180 (a line has no inherent direction, so angles are taken mod 180).
    0 deg = horizontal, 90 deg = vertical."""
    if len(point_coords) < 2:
        return 0.0
    ys, xs = point_coords[:, 0].astype(np.float64), point_coords[:, 1].astype(np.float64)
    if np.ptp(xs) < 1e-9 and np.ptp(ys) < 1e-9:
        return 0.0
    cov = np.cov(np.vstack([xs, ys]))
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    principal = eigenvectors[:, np.argmax(eigenvalues)]
    angle = np.degrees(np.arctan2(principal[1], principal[0]))
    return float(angle % 180.0)


@dataclass
class CrackMeasurement:
    id: int
    length_px: float
    average_width_px: float
    max_width_px: float
    area_px: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    orientation_deg: float


@dataclass
class MeasurementSummary:
    crack_count: int
    total_length_px: float
    average_width_px: float
    max_width_px: float
    coverage_percentage: float
    largest_crack_length_px: float
    branch_count: int
    orientation_mean_deg: float
    orientation_std_deg: float
    cracks: list[CrackMeasurement] = field(default_factory=list)


def _extract_padded_component_mask(labels: np.ndarray, component_id: int, bbox: tuple[int, int, int, int], margin: int = 10) -> np.ndarray:
    """Crops the component with a real background margin around it. Cropping
    exactly to the component's bounding box (as cv2.connectedComponentsWithStats
    reports it) leaves ZERO background pixels inside the crop whenever the
    component fills its own bbox (e.g. any solid rectangle) — distance_transform_edt
    then has no background to measure distance to and returns nonsense (the
    crop's own diagonal-scale distance instead of the true local half-width).
    np.pad guarantees background context even when the component touches the
    full image's edge, where a plain wider slice wouldn't have anywhere to
    expand into."""
    x, y, w, h = bbox
    img_h, img_w = labels.shape
    y0, y1 = max(0, y - margin), min(img_h, y + h + margin)
    x0, x1 = max(0, x - margin), min(img_w, x + w + margin)
    crop = (labels[y0:y1, x0:x1] == component_id).astype(np.uint8)
    return np.pad(crop, pad_width=margin, mode="constant", constant_values=0)


def _measure_single_component(labels: np.ndarray, component_id: int, bbox: tuple[int, int, int, int], area_px: int) -> CrackMeasurement:
    local_mask = _extract_padded_component_mask(labels, component_id, bbox)
    local_skeleton = skeletonize_mask(local_mask)
    local_distance = distance_transform(local_mask)

    length_px = skeleton_length_px(local_skeleton)

    skeleton_points = np.column_stack(np.nonzero(local_skeleton))
    if len(skeleton_points) > 0:
        widths = 2.0 * local_distance[local_skeleton.astype(bool)]
        average_width_px = float(widths.mean())
        max_width_px = float(widths.max())
        orientation_deg = orientation_degrees(skeleton_points)
    else:
        # component too small to skeletonize into a line (e.g. a single
        # isolated blob a few pixels wide) — fall back to its raw pixel
        # geometry rather than reporting zero-width nonsense.
        object_points = np.column_stack(np.nonzero(local_mask))
        average_width_px = max_width_px = float(np.sqrt(area_px))
        length_px = max(length_px, float(np.sqrt(area_px)))
        orientation_deg = orientation_degrees(object_points)

    return CrackMeasurement(
        id=component_id,
        length_px=length_px,
        average_width_px=average_width_px,
        max_width_px=max_width_px,
        area_px=area_px,
        bbox=bbox,
        orientation_deg=orientation_deg,
    )


def measure_cracks(binary_mask: np.ndarray, min_component_area_px: int = 5) -> MeasurementSummary:
    """binary_mask: cleaned, post-processed uint8 mask ({0, 1} or {0, 255})."""
    mask = (binary_mask > 0).astype(np.uint8)
    total_pixels = mask.size
    coverage_percentage = float(mask.sum()) / total_pixels * 100.0 if total_pixels else 0.0

    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    cracks: list[CrackMeasurement] = []
    for component_id in range(1, num_labels):  # 0 is background
        x, y, w, h, area = stats[component_id]
        if area < min_component_area_px:
            continue
        measurement = _measure_single_component(labels, component_id, (int(x), int(y), int(w), int(h)), int(area))
        cracks.append(measurement)

    full_skeleton = skeletonize_mask(mask)
    topology = analyze_skeleton_topology(full_skeleton)

    if cracks:
        total_length_px = sum(c.length_px for c in cracks)
        # length-weighted average width: a 200px crack at 3px wide and a 5px
        # crack at 8px wide shouldn't contribute equally to "average width".
        weighted_width_sum = sum(c.average_width_px * c.length_px for c in cracks)
        average_width_px = weighted_width_sum / total_length_px if total_length_px > 0 else float(np.mean([c.average_width_px for c in cracks]))
        max_width_px = max(c.max_width_px for c in cracks)
        largest_crack_length_px = max(c.length_px for c in cracks)
        orientations = np.array([c.orientation_deg for c in cracks])
        orientation_mean_deg = float(orientations.mean())
        orientation_std_deg = float(orientations.std())
    else:
        total_length_px = average_width_px = max_width_px = largest_crack_length_px = 0.0
        orientation_mean_deg = orientation_std_deg = 0.0

    return MeasurementSummary(
        crack_count=len(cracks),
        total_length_px=total_length_px,
        average_width_px=average_width_px,
        max_width_px=max_width_px,
        coverage_percentage=coverage_percentage,
        largest_crack_length_px=largest_crack_length_px,
        branch_count=topology.branch_point_count,
        orientation_mean_deg=orientation_mean_deg,
        orientation_std_deg=orientation_std_deg,
        cracks=cracks,
    )
