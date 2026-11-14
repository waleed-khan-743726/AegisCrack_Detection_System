import numpy as np
import pytest

from utils import augmentation as aug


def _synthetic_pair():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(200, 250, 3), dtype=np.uint8)
    mask = np.zeros((200, 250), dtype=np.uint8)
    mask[90:110, :] = 255  # a horizontal "crack" band
    return image, mask


@pytest.mark.parametrize("policy_name", list(aug.POLICIES))
def test_policy_runs_and_resizes(policy_name):
    image, mask = _synthetic_pair()
    transform = aug.get_policy(policy_name, image_size=128)
    out = transform(image=image, mask=mask)
    assert out["image"].shape == (128, 128, 3)
    assert out["mask"].shape == (128, 128)


def test_none_policy_only_resizes_no_geometric_change_on_solid_image():
    # A solid-colour image can't reveal geometric changes, but confirms the
    # "none" policy doesn't error and still applies the mandatory resize.
    image = np.full((200, 250, 3), 100, dtype=np.uint8)
    mask = np.zeros((200, 250), dtype=np.uint8)
    transform = aug.get_policy("none", image_size=96)
    out = transform(image=image, mask=mask)
    assert out["image"].shape[:2] == (96, 96)
    assert np.all(out["image"] == 100)


def test_unknown_policy_raises():
    with pytest.raises(ValueError):
        aug.get_policy("not_a_real_policy")


def test_mask_stays_binary_valued_after_geometric_augmentation():
    # Geometric transforms (rotate, crop, perspective) can introduce
    # interpolation artifacts at mask edges if the wrong interpolation mode
    # is used — Albumentations should default to nearest-neighbour for masks,
    # so values must stay in the original {0, 255} set.
    image, mask = _synthetic_pair()
    transform = aug.get_policy("full", image_size=200)
    out = transform(image=image, mask=mask)
    assert set(np.unique(out["mask"]).tolist()) <= {0, 255}
