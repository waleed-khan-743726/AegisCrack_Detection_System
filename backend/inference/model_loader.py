"""Loads the trained ONNX crack segmentation model and runs inference,
reproducing the exact preprocessing pipeline and normalization it was
trained with (read from config/training_config.json — the winning choices
from the Colab ablation stages, not hardcoded assumptions here).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from utils.preprocessing import apply_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "onnx" / "crack_segmentation.onnx"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "training_config.json"


@dataclass
class InferenceOutput:
    probability_map: np.ndarray  # float32, HxW, values in [0, 1], at original image resolution
    binary_mask: np.ndarray  # uint8, HxW, values in {0, 1}, at original image resolution
    inference_time_ms: float
    confidence: float  # mean pixel-wise confidence of whatever was predicted (crack or background)


class CrackSegmentationModel:
    """Thin, fully-offline ONNX Runtime wrapper. Construction fails loudly if
    the model or its training config are missing — there is no fallback to a
    fake/random model, per this project's no-simulation requirement."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        mask_threshold: float = 0.5,
    ) -> None:
        model_path = Path(model_path)
        config_path = Path(config_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"No trained model at {model_path}. Run the Colab training notebook "
                "(training/notebooks/colab_training.ipynb) and copy exports/model.onnx "
                "+ exports/model.onnx.data to models/onnx/ — see docs/training_guide.md."
            )
        if not config_path.exists():
            raise FileNotFoundError(
                f"No training config at {config_path}. It ships alongside the model "
                "export (exports/training_config.json) — copy it to config/ as well."
            )

        with open(config_path) as f:
            self.config = json.load(f)

        self.image_size: int = self.config["image_size"]
        self.preprocessing_pipeline: str = self.config["preprocessing_pipeline"]
        self.mean = np.array(self.config["normalization"]["mean"], dtype=np.float32)
        self.std = np.array(self.config["normalization"]["std"], dtype=np.float32)
        self.mask_threshold = mask_threshold

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input_name = self.session.get_inputs()[0].name

    def _preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image_bgr, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        processed = apply_pipeline(resized, self.preprocessing_pipeline)
        normalized = processed.astype(np.float32) / 255.0
        normalized = (normalized - self.mean) / self.std
        chw = normalized.transpose(2, 0, 1)[None].astype(np.float32)  # 1x3xHxW
        return chw

    def predict(self, image_bgr: np.ndarray) -> InferenceOutput:
        """image_bgr: HxWx3 uint8, OpenCV BGR convention, any resolution."""
        original_h, original_w = image_bgr.shape[:2]

        t0 = time.perf_counter()
        input_tensor = self._preprocess(image_bgr)
        logits = self.session.run(None, {self._input_name: input_tensor})[0][0, 0]  # HxW at image_size
        probability_map_small = 1.0 / (1.0 + np.exp(-logits))
        inference_time_ms = (time.perf_counter() - t0) * 1000.0

        # resize the probability map (not the thresholded mask) back to the
        # original resolution, then threshold — preserves boundary quality
        # far better than nearest-neighbour resizing an already-binary mask.
        probability_map = cv2.resize(
            probability_map_small.astype(np.float32), (original_w, original_h), interpolation=cv2.INTER_LINEAR
        )
        binary_mask = (probability_map > self.mask_threshold).astype(np.uint8)

        predicted_prob_of_assigned_class = np.where(binary_mask == 1, probability_map, 1.0 - probability_map)
        confidence = float(predicted_prob_of_assigned_class.mean())

        return InferenceOutput(
            probability_map=probability_map,
            binary_mask=binary_mask,
            inference_time_ms=inference_time_ms,
            confidence=confidence,
        )
