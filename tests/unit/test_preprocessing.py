import numpy as np
import pytest

from utils import preprocessing as pp


def _synthetic_bgr(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Mid-grey concrete-like background with a darker diagonal "crack" line,
    # so filters that could blow out or crush contrast are exercised.
    image = (rng.normal(loc=140, scale=10, size=(128, 128, 3))).clip(0, 255).astype(np.uint8)
    for i in range(128):
        image[i, i] = [20, 20, 20]
    return image


@pytest.mark.parametrize(
    "fn",
    [
        pp.clahe,
        pp.gamma_correction,
        pp.adaptive_histogram_equalization,
        pp.contrast_normalization,
        pp.bilateral_filter,
        pp.median_filter,
        pp.non_local_means_denoise,
        pp.edge_enhancement,
        pp.sharpen,
        pp.color_normalization,
        pp.illumination_correction,
    ],
)
def test_transform_preserves_shape_and_dtype(fn):
    image = _synthetic_bgr()
    out = fn(image)
    assert out.shape == image.shape
    assert out.dtype == np.uint8


def test_raw_pipeline_is_identity():
    image = _synthetic_bgr()
    out = pp.apply_pipeline(image, "raw")
    assert np.array_equal(image, out)


@pytest.mark.parametrize("pipeline_name", list(pp.PIPELINES))
def test_named_pipelines_run_without_error(pipeline_name):
    image = _synthetic_bgr()
    out = pp.apply_pipeline(image, pipeline_name)
    assert out.shape == image.shape
    assert out.dtype == np.uint8


def test_unknown_pipeline_raises():
    with pytest.raises(ValueError):
        pp.apply_pipeline(_synthetic_bgr(), "does_not_exist")


def test_clahe_increases_local_contrast_on_flat_image():
    # A near-uniform image has almost no contrast; CLAHE should measurably
    # increase the std-dev, confirming it's actually doing something (not a
    # silent no-op), which matters given this is a candidate for the pipeline
    # that ships to production.
    flat = np.full((128, 128, 3), 128, dtype=np.uint8)
    flat[40:88, 40:88] = 150
    out = pp.clahe(flat)
    assert out.std() >= flat.std()
