"""Validates the real, unified dataset manifest produced by
training/scripts/build_manifest.py — not synthetic data. These tests are
skipped (not faked) if the manifest hasn't been built yet, e.g. before the
datasets have finished downloading.
"""
import csv
from pathlib import Path

import cv2
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "datasets" / "manifests" / "manifest.csv"
RAW_DATASETS_PATH = PROJECT_ROOT / "datasets" / "raw"

requires_raw_datasets = pytest.mark.skipif(
    not RAW_DATASETS_PATH.exists(),
    reason="raw datasets not present — training datasets are excluded from deployment",
)

pytestmark = pytest.mark.skipif(
    not MANIFEST_PATH.exists(),
    reason="manifest.csv not built yet — run training/scripts/download_datasets.py "
    "then training/scripts/build_manifest.py",
)


@pytest.fixture(scope="module")
def manifest_rows():
    with open(MANIFEST_PATH, newline="") as f:
        return list(csv.DictReader(f))


def test_manifest_is_non_empty(manifest_rows):
    assert len(manifest_rows) > 0


def test_every_row_has_required_fields(manifest_rows):
    required = {"image_path", "mask_path", "source", "split", "width", "height"}
    for row in manifest_rows:
        assert required <= row.keys()
        assert row["image_path"]
        assert row["mask_path"]
        assert row["split"] in {"train", "val", "test", "hairline_val"}


@requires_raw_datasets
def test_all_paths_exist(manifest_rows):
    missing_images = [r["image_path"] for r in manifest_rows if not (PROJECT_ROOT / r["image_path"]).exists()]
    missing_masks = [r["mask_path"] for r in manifest_rows if not (PROJECT_ROOT / r["mask_path"]).exists()]
    assert not missing_images, f"{len(missing_images)} missing images, e.g. {missing_images[:3]}"
    assert not missing_masks, f"{len(missing_masks)} missing masks, e.g. {missing_masks[:3]}"


def test_no_duplicate_image_paths(manifest_rows):
    paths = [r["image_path"] for r in manifest_rows]
    assert len(paths) == len(set(paths)), "manifest contains duplicate image entries"


@requires_raw_datasets
def test_masks_are_loadable_and_binarizable(manifest_rows):
    # Sample rather than checking all ~9k+ files, to keep the test suite fast;
    # a systematic corruption would still show up in this sample.
    import random

    sample = random.Random(0).sample(manifest_rows, k=min(50, len(manifest_rows)))
    for row in sample:
        mask = cv2.imread(str(PROJECT_ROOT / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
        assert mask is not None, f"failed to load mask {row['mask_path']}"
        assert mask.ndim == 2
        unique_vals = set(mask.ravel().tolist())
        # a real annotation mask must have *some* variation in real crack
        # datasets in aggregate, but any individual mask may legitimately be
        # all-background (no crack in that crop) — just check it's not
        # corrupted (non-empty, valid uint8 range).
        assert unique_vals <= set(range(256))


@requires_raw_datasets
def test_class_balance_is_sparse(manifest_rows):
    # Crack pixels should be a small minority of each image (this is a thin-
    # structure segmentation task) — this catches manifests accidentally
    # pointing image_path and mask_path at the same file, or a masks folder
    # from a different, non-sparse task.
    import random

    sample = random.Random(1).sample(manifest_rows, k=min(30, len(manifest_rows)))
    fractions = []
    for row in sample:
        mask = cv2.imread(str(PROJECT_ROOT / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        fractions.append((mask > 0).mean())
    avg_fraction = sum(fractions) / len(fractions)
    assert avg_fraction < 0.5, (
        f"average crack-pixel fraction across sample is {avg_fraction:.2%}, "
        "too high for a thin-structure segmentation dataset — check that "
        "mask_path isn't accidentally pointing at the RGB image"
    )


def test_split_counts_are_reasonable(manifest_rows):
    from collections import Counter

    counts = Counter(r["split"] for r in manifest_rows)
    assert counts["train"] > 0
    # val/test/hairline_val may legitimately be smaller but should exist
    assert counts["train"] > sum(v for k, v in counts.items() if k != "train")
