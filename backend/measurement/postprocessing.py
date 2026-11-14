"""Post-processing for a raw binary crack mask: morphological cleanup,
connected-component filtering, skeletonization, and distance-transform-based
width estimation. Everything here operates on real numpy arrays — no
model/AI involved past this point, just deterministic image processing.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import remove_small_holes, remove_small_objects, skeletonize


def morphological_close(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Bridges small gaps along a crack caused by noisy/under-confident
    segmentation at low-contrast points, without thickening the crack much."""
    if kernel_size <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)


def morphological_open(mask: np.ndarray, kernel_size: int = 0) -> np.ndarray:
    """Removes thin spurious noise specks. Off by default (kernel_size=0):
    for a thin-structure task, opening can erase genuinely thin hairline
    cracks just as easily as noise, so it's opt-in, not a default step."""
    if kernel_size <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)


def remove_small_components(mask: np.ndarray, min_size_px: int = 20) -> np.ndarray:
    cleaned = remove_small_objects(mask.astype(bool), max_size=min_size_px - 1)
    return cleaned.astype(np.uint8)


def fill_small_holes(mask: np.ndarray, max_hole_size_px: int = 20) -> np.ndarray:
    # new skimage semantics: max_size fills holes <= max_size, which matches
    # this function's own "largest hole size to fill" parameter directly.
    filled = remove_small_holes(mask.astype(bool), max_size=max_hole_size_px)
    return filled.astype(np.uint8)


def postprocess_mask(
    binary_mask: np.ndarray,
    close_kernel_size: int = 3,
    open_kernel_size: int = 0,
    min_component_size_px: int = 20,
    max_hole_size_px: int = 20,
) -> np.ndarray:
    """Full cleanup pipeline in a deliberate order: close gaps first (while
    noise specks are still separate objects and easy to remove next), then
    drop small components, then fill tiny holes inside surviving components,
    then an optional final opening pass."""
    mask = morphological_close(binary_mask, close_kernel_size)
    mask = remove_small_components(mask, min_component_size_px)
    mask = fill_small_holes(mask, max_hole_size_px)
    mask = morphological_open(mask, open_kernel_size)
    return mask.astype(np.uint8)


def skeletonize_mask(binary_mask: np.ndarray) -> np.ndarray:
    """Medial-axis-style 1px-wide skeleton, used as the basis for length and
    (with the distance transform) width measurement."""
    return skeletonize(binary_mask.astype(bool)).astype(np.uint8)


def distance_transform(binary_mask: np.ndarray) -> np.ndarray:
    """Euclidean distance, in pixels, from each foreground pixel to the
    nearest background pixel. At a skeleton pixel this approximates the
    local crack half-width, so `2 * distance_transform(mask)[skeleton]`
    gives a real, per-point, subpixel width estimate along the crack — not a
    single average width for the whole blob."""
    return ndimage.distance_transform_edt(binary_mask.astype(bool)).astype(np.float32)


@dataclass
class SkeletonGraph:
    """Skeleton pixels classified by local connectivity, used for both length
    (endpoint-to-endpoint path length is approximated by skeleton pixel count
    with diagonal-step correction) and branch counting."""

    skeleton: np.ndarray
    endpoints: np.ndarray  # boolean mask, same shape as skeleton
    branch_points: np.ndarray  # boolean mask, same shape as skeleton
    branch_point_count: int


def analyze_skeleton_topology(skeleton: np.ndarray) -> SkeletonGraph:
    """Classifies each skeleton pixel by its 8-neighbourhood connectivity:
    1 neighbour = endpoint, 3+ neighbours = branch point. Standard skeleton
    topology analysis (used e.g. in crack-network branching studies)."""
    skeleton_bool = skeleton.astype(bool)
    neighbor_count = ndimage.convolve(
        skeleton_bool.astype(np.uint8),
        np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]),
        mode="constant",
        cval=0,
    )
    neighbor_count = neighbor_count * skeleton_bool  # only count at skeleton pixels

    endpoints = skeleton_bool & (neighbor_count == 1)
    branch_points = skeleton_bool & (neighbor_count >= 3)

    return SkeletonGraph(
        skeleton=skeleton,
        endpoints=endpoints,
        branch_points=branch_points,
        branch_point_count=int(branch_points.sum()),
    )
