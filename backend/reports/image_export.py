"""Save a mask/overlay/skeleton array to a PNG file via OpenCV, matching the
BGR (OpenCV-convention) array format used throughout utils/preprocessing.py."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def export_png(image: np.ndarray, output_path: str | Path, input_is_bgr: bool = True) -> Path:
    """Grayscale/single-channel arrays (masks, skeletons) are written as-is.
    Colour arrays are assumed BGR by default, per this project's convention;
    pass input_is_bgr=False for an RGB array (e.g. straight out of PIL) and
    it will be converted before saving, since cv2.imwrite expects BGR."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if image.ndim == 3 and image.shape[2] == 3 and not input_is_bgr:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    success = cv2.imwrite(str(output_path), image)
    if not success:
        raise IOError(f"cv2.imwrite failed to write PNG to {output_path}")

    return output_path
