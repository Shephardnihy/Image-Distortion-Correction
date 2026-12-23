import numpy as np
import pytest
from image_distortion_correction.simulation.scoring import residual, summarize


def test_shift_and_shared_bias():
    u = np.zeros((3, 2, 13, 17), np.float32)
    u[:, 0], u[:, 1] = 2, -1
    err, valid = residual(u, -u)
    assert valid.sum() == 3 * 15 * 12
    assert summarize(err, valid, 9.765625)[0]["absolute_rmse_pm"] == 0
    bad = summarize(*residual(u, u), 9.765625)[0]
    assert bad["absolute_dx_pm"] == 4 * 9.765625
    assert bad["absolute_dy_pm"] == -2 * 9.765625
    assert bad["relative_rmse_pm"] == 0
    with pytest.raises(ValueError, match="Empty"):
        summarize(err, valid, 1, np.zeros_like(valid[0]))


def test_spatial_composition():
    u = np.zeros((2, 2, 16, 16), np.float32)
    assert summarize(*residual(u, u), 1)[0]["absolute_rmse_pm"] == 0
    u[:, 0] = np.arange(16)[:, None] / 4
    u[:, 1] = 0.5
    p = -u
    p[:, 0] += 0.125
    assert summarize(*residual(u, p), 1)[0]["absolute_rmse_pm"] < 1e-6
    assert summarize(*residual(u, -u), 1)[0]["absolute_rmse_pm"] > 0.1
