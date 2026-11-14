"""Augmentation pipelines for crack segmentation training, built on Albumentations.

Per the brief's own instruction ("only keep augmentations that improve
validation accuracy"), this module doesn't declare one augmentation set as
correct — it exposes named candidate policies, and the Colab training notebook
ablates each candidate against a no-augmentation baseline on held-out
validation Dice/IoU, keeping only what actually helps. `FULL_POLICY` lists
every candidate from the brief for that ablation; `get_policy(name)` returns
whichever policy the ablation selected for the final training run.
"""
from __future__ import annotations

import albumentations as A


def geometric_transforms() -> list[A.BasicTransform]:
    return [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5, border_mode=0),
        A.RandomResizedCrop(size=(400, 400), scale=(0.7, 1.0), p=0.3),
        A.Perspective(scale=(0.02, 0.08), p=0.2),
        A.ElasticTransform(alpha=1, sigma=30, p=0.15),
    ]


def photometric_transforms() -> list[A.BasicTransform]:
    return [
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.2),
        A.MotionBlur(blur_limit=5, p=0.15),
        A.RandomShadow(p=0.15),
    ]


def occlusion_transforms() -> list[A.BasicTransform]:
    return [
        A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(0.02, 0.1),
            hole_width_range=(0.02, 0.1),
            fill=0,
            p=0.2,
        ),
    ]


POLICIES: dict[str, list] = {
    "none": [],
    "geometric_only": geometric_transforms(),
    "photometric_only": photometric_transforms(),
    "standard": geometric_transforms() + photometric_transforms()[:2],
    "full": geometric_transforms() + photometric_transforms() + occlusion_transforms(),
}


def get_policy(name: str, image_size: int = 400) -> A.Compose:
    if name not in POLICIES:
        raise ValueError(f"Unknown augmentation policy: {name!r}. Options: {list(POLICIES)}")
    transforms = list(POLICIES[name]) + [
        A.Resize(height=image_size, width=image_size),
    ]
    return A.Compose(transforms)


# Mixup/mosaic are deliberately not implemented as Albumentations transforms:
# both require sampling a *second* image/mask pair (batch-level, not a
# per-sample pipeline step), so they're applied at the Dataset/collate level.
# See utils/dataset.py:CrackSegmentationDataset(mixup_prob=...).
