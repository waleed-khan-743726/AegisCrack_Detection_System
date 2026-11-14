"""PyTorch Dataset for the unified crack segmentation manifest.

Shared by local dataset-validation tests and the Colab training notebook (the
notebook imports this module directly rather than re-implementing loading
logic, so what gets validated locally is exactly what gets trained on).
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Callable

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.augmentation import get_policy
from utils.preprocessing import apply_pipeline

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Manifest image/mask paths are stored relative to the project root (see
# training/scripts/build_manifest.py:_relpath) so the manifest is portable
# across machines — resolve them against that root here.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_manifest(manifest_csv: str | Path, split: str | None = None) -> list[dict]:
    with open(manifest_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    return rows


class CrackSegmentationDataset(Dataset):
    """Loads (image, binary mask) pairs from a manifest CSV built by
    training/scripts/build_manifest.py.

    Args:
        manifest_csv: path to manifest.csv (image_path, mask_path, source, split, ...)
        split: one of the split values present in the manifest ("train", "val",
            "test", "hairline_val"). Pass None to use every row.
        image_size: images/masks are resized (post-augmentation) to this square size.
        preprocessing: name of a pipeline in utils.preprocessing.PIPELINES.
        augmentation: name of a policy in utils.augmentation.POLICIES. Should be
            "none" for val/test splits — augmentation is a training-only concern.
        mixup_prob: probability of blending each sample with a second randomly
            drawn sample (mixup). Batch-level in effect but implemented per-item
            since PyTorch DataLoader collates independently-sampled items.
        mixup_alpha: Beta(alpha, alpha) shape parameter for the blend ratio.
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        split: str | None,
        image_size: int = 400,
        preprocessing: str = "raw",
        augmentation: str = "none",
        mixup_prob: float = 0.0,
        mixup_alpha: float = 0.2,
    ) -> None:
        self.rows = load_manifest(manifest_csv, split)
        if not self.rows:
            raise ValueError(f"No rows found for split={split!r} in {manifest_csv}")
        self.image_size = image_size
        self.preprocessing = preprocessing
        self.augment: A.Compose = get_policy(augmentation, image_size=image_size)
        self.mixup_prob = mixup_prob
        self.mixup_alpha = mixup_alpha

    def __len__(self) -> int:
        return len(self.rows)

    def _load_pair(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        row = self.rows[index]
        image_path = PROJECT_ROOT / row["image_path"]
        mask_path = PROJECT_ROOT / row["mask_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(image_path)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mask_path)

        image = apply_pipeline(image, self.preprocessing)
        augmented = self.augment(image=image, mask=mask)
        image, mask = augmented["image"], augmented["mask"]

        # binarize: any non-zero mask pixel is "crack". Source datasets vary
        # in whether they encode crack as 255, 1, or a class index — all are
        # captured by this threshold since background is always 0.
        mask = (mask > 0).astype(np.float32)
        return image, mask

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image, mask = self._load_pair(index)

        if self.mixup_prob > 0 and random.random() < self.mixup_prob and len(self.rows) > 1:
            other_index = random.randrange(len(self.rows))
            other_image, other_mask = self._load_pair(other_index)
            lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
            image = (lam * image.astype(np.float32) + (1 - lam) * other_image.astype(np.float32)).astype(np.uint8)
            # masks combine via max, not blend: a pixel is still "crack" if
            # either source considered it a crack — blending mask intensities
            # would produce meaningless fractional labels for a binary task.
            mask = np.maximum(mask, other_mask)

        image = image.astype(np.float32) / 255.0
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()

        return {"image": image_tensor, "mask": mask_tensor, "path": self.rows[index]["image_path"]}
