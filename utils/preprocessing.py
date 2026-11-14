"""Candidate image preprocessing techniques for crack images.

Each function is a standalone, independently-toggleable transform operating on
a uint8 BGR (OpenCV-convention) image. None of these is assumed to be "the
best" a priori — the Colab training notebook (training/notebooks/) runs a
comparative ablation of these candidates against validation Dice/IoU and picks
the pipeline that actually helps, per the project's "automatically determine
which preprocessing pipeline is optimal" requirement. This module is the
shared implementation both the notebook and the local inference backend import,
so whatever wins during training is exactly what runs at inference time.
"""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization, applied on the L channel
    of LAB colour space so chroma is preserved."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe_op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    l = clahe_op.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def gamma_correction(image: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    """gamma > 1 darkens, gamma < 1 brightens."""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(image, table)


def adaptive_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Global histogram equalization on the luminance channel (no clipping,
    contrast with CLAHE's local+clipped approach)."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y = cv2.equalizeHist(y)
    return cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)


def contrast_normalization(image: np.ndarray, alpha: float = 1.3, beta: int = 0) -> np.ndarray:
    """Linear contrast/brightness rescale: out = alpha * in + beta."""
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def bilateral_filter(image: np.ndarray, d: int = 9, sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
    """Edge-preserving smoothing — reduces surface-texture noise without
    blurring crack edges, unlike a plain Gaussian blur."""
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    return cv2.medianBlur(image, kernel_size)


def non_local_means_denoise(image: np.ndarray, h: float = 8, template_window: int = 7, search_window: int = 21) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(image, None, h, h, template_window, search_window)


def edge_enhancement(image: np.ndarray, amount: float = 0.5) -> np.ndarray:
    """Unsharp-mask style edge enhancement to accentuate thin crack boundaries."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=3)
    return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)


def sharpen(image: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(image, -1, kernel)


def color_normalization(image: np.ndarray) -> np.ndarray:
    """Per-channel min-max stretch to [0, 255] — corrects colour-cast drift
    between images captured under different lighting/cameras."""
    out = np.empty_like(image)
    for c in range(image.shape[2]):
        channel = image[:, :, c].astype(np.float32)
        c_min, c_max = channel.min(), channel.max()
        if c_max - c_min < 1e-6:
            out[:, :, c] = image[:, :, c]
        else:
            out[:, :, c] = ((channel - c_min) / (c_max - c_min) * 255).astype(np.uint8)
    return out


def illumination_correction(image: np.ndarray, kernel_size: int = 51) -> np.ndarray:
    """Estimates the illumination field via large-kernel Gaussian blur on the
    luminance channel and divides it out, flattening uneven lighting/shadows
    across the concrete surface."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    illumination = cv2.GaussianBlur(y, (kernel_size, kernel_size), 0).astype(np.float32) + 1e-6
    y_corrected = np.clip((y.astype(np.float32) / illumination) * illumination.mean(), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((y_corrected, cr, cb)), cv2.COLOR_YCrCb2BGR)


# Named pipeline presets. Each is a list of callables applied in order.
# "raw" is the no-op baseline every other preset is compared against.
PIPELINES: dict[str, list] = {
    "raw": [],
    "clahe_only": [clahe],
    "clahe_bilateral": [bilateral_filter, clahe],
    "illumination_clahe": [illumination_correction, clahe],
    "clahe_sharpen": [clahe, sharpen],
    "full": [illumination_correction, bilateral_filter, clahe, edge_enhancement],
}


def apply_pipeline(image: np.ndarray, pipeline_name: str) -> np.ndarray:
    if pipeline_name not in PIPELINES:
        raise ValueError(f"Unknown preprocessing pipeline: {pipeline_name!r}. Options: {list(PIPELINES)}")
    out = image
    for fn in PIPELINES[pipeline_name]:
        out = fn(out)
    return out
