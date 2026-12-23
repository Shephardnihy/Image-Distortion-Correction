"""Notebook catalog and pull-field contract."""
import numpy as np
import pytest
import torch
from scipy.ndimage import map_coordinates

from image_distortion_correction.displacement_models import FIELD_MODELS
from image_distortion_correction.models import ALL_MODEL_METHODS, MODEL_METHODS, fit_model
from image_distortion_correction.residuals import warp


def test_catalog():
    assert set(FIELD_MODELS) <= set(ALL_MODEL_METHODS.values())
    assert len(set(ALL_MODEL_METHODS.values())) == len(ALL_MODEL_METHODS)
    assert MODEL_METHODS.items() <= ALL_MODEL_METHODS.items()
    assert set(MODEL_METHODS.values()) == {
        "dense", "temporal_siren", "row_fourier_xy", "joint_local", "joint_spectral", "joint_jitter", "joint_lowrank",
    }
    assert MODEL_METHODS["Berkels"] == "dense"
    assert MODEL_METHODS["Joint + Wavelet"] == "joint_jitter"
    with pytest.raises(ValueError, match="Unknown model"):
        fit_model(None, "unknown")


def test_inverse_offsets():
    raw = np.arange(60, dtype="f").reshape(1, 6, 10)
    field = np.zeros((2, 1, 6), dtype="f")
    field[0] = 1
    field[1] = -.5
    offsets = np.empty((1, 2, 6, 10), dtype="f")
    result, _ = warp(raw, field, np.zeros((1, 10)), 0*field, None, offsets=offsets)
    np.testing.assert_allclose(offsets[0, 0, :-1, 1:], -1)
    np.testing.assert_allclose(offsets[0, 1, :-1], .5)
    np.testing.assert_allclose(result[0, :-1, 1:], raw[0, :-1, :-1]+5)


@pytest.fixture(scope="module")
def sample():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield np.random.default_rng(123).normal(size=(2, 481, 128)).astype("f")
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("key", ALL_MODEL_METHODS.values())
def test_notebook_fit(sample, key):
    a = sample[:, :48, :48] if key in FIELD_MODELS else sample
    fit = fit_model(a, key, device="cpu", iterations=1, steps=2, refine_steps=1)
    assert fit.corrected.shape == a.shape
    assert fit.fields.shape == (len(a), 2, *a.shape[1:])
    assert fit.fields.dtype == fit.corrected.dtype == np.float32
    assert fit.curves
    if key == "joint_jitter":
        assert set(fit.curves) == {"Specimen loss", "frozen MSE", "joint MSE"}
    if key not in FIELD_MODELS:
        y, x = np.indices(a.shape[1:])
        dx, dy = fit.fields[0]
        fourier = key.startswith("row_fourier")
        expected = map_coordinates(a[0], [y+dy, x+dx], order=3 if fourier else 1,
                                   mode="nearest" if fourier else "constant")
        np.testing.assert_allclose(fit.corrected[0], expected, atol=2e-4)
