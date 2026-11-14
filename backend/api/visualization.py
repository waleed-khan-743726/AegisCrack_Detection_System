"""Renders the visualization variants the dashboard displays (enhanced,
mask, overlay, heatmap, skeleton) from a stored analysis's raw arrays.
Pure image processing — no model calls here, everything is derived from
data already computed once during analysis.
"""
from __future__ import annotations

import cv2
import numpy as np

from backend.measurement.postprocessing import skeletonize_mask
from utils.preprocessing import apply_pipeline


def render_enhanced(original_bgr: np.ndarray, preprocessing_pipeline: str) -> np.ndarray:
    return apply_pipeline(original_bgr, preprocessing_pipeline)


def render_mask(cleaned_mask: np.ndarray) -> np.ndarray:
    return (cleaned_mask * 255).astype(np.uint8)


def render_overlay(original_bgr: np.ndarray, cleaned_mask: np.ndarray, color=(0, 0, 255), alpha: float = 0.45) -> np.ndarray:
    overlay = original_bgr.copy()
    overlay[cleaned_mask.astype(bool)] = color
    return cv2.addWeighted(original_bgr, 1 - alpha, overlay, alpha, 0)


def render_heatmap(original_bgr: np.ndarray, probability_map: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    normalized = np.clip(probability_map * 255, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    return cv2.addWeighted(original_bgr, 1 - alpha, colored, alpha, 0)


def render_skeleton(original_bgr: np.ndarray, cleaned_mask: np.ndarray, color=(0, 255, 255)) -> np.ndarray:
    skeleton = skeletonize_mask(cleaned_mask)
    # dilate 1px purely for visibility — a literal 1px skeleton is nearly
    # invisible at typical display sizes/zoom levels.
    dilated = cv2.dilate(skeleton, np.ones((2, 2), np.uint8))
    out = original_bgr.copy()
    out[dilated.astype(bool)] = color
    return out


def encode_png(image_bgr: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buffer.tobytes()
