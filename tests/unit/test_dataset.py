from pathlib import Path

import pytest
import torch

from utils.dataset import CrackSegmentationDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "datasets" / "manifests" / "manifest.csv"
RAW_DATASETS_PATH = PROJECT_ROOT / "datasets" / "raw"

pytestmark = pytest.mark.skipif(
    not (MANIFEST_PATH.exists() and RAW_DATASETS_PATH.exists()),
    reason="raw datasets not present — training datasets are excluded from deployment",
)


@pytest.fixture(scope="module")
def train_dataset():
    return CrackSegmentationDataset(
        MANIFEST_PATH, split="train", image_size=128, preprocessing="clahe_only", augmentation="standard"
    )


@pytest.fixture(scope="module")
def val_dataset():
    return CrackSegmentationDataset(
        MANIFEST_PATH, split="val", image_size=128, preprocessing="clahe_only", augmentation="none"
    )


def test_dataset_length_matches_split(train_dataset):
    assert len(train_dataset) > 0


def test_getitem_shapes_and_dtypes(train_dataset):
    sample = train_dataset[0]
    assert sample["image"].shape == (3, 128, 128)
    assert sample["mask"].shape == (1, 128, 128)
    assert sample["image"].dtype == torch.float32
    assert sample["mask"].dtype == torch.float32


def test_mask_values_are_binary(val_dataset):
    sample = val_dataset[0]
    unique_vals = torch.unique(sample["mask"])
    assert set(unique_vals.tolist()) <= {0.0, 1.0}


def test_image_is_normalized_not_raw_pixel_range(train_dataset):
    # After ImageNet normalization, values should not sit in raw [0, 255] —
    # this catches a forgotten /255 or normalization step regression.
    sample = train_dataset[0]
    assert sample["image"].max() < 10.0
    assert sample["image"].min() > -10.0


def test_mixup_blends_two_masks_via_max(train_dataset):
    mixed = CrackSegmentationDataset(
        MANIFEST_PATH,
        split="train",
        image_size=64,
        preprocessing="raw",
        augmentation="none",
        mixup_prob=1.0,  # force mixup every call for a deterministic-ish test
    )
    sample = mixed[0]
    # mixup mask combination is via max(), so it must still be binary {0, 1}
    # even though the image channel is a genuine float blend.
    unique_vals = torch.unique(sample["mask"])
    assert set(unique_vals.tolist()) <= {0.0, 1.0}


def test_invalid_split_raises_clear_error():
    with pytest.raises(ValueError):
        CrackSegmentationDataset(MANIFEST_PATH, split="not_a_real_split")
