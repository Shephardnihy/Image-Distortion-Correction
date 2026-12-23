import numpy as np
import pytest
from image_distortion_correction.simulation.render import warp, observe


def test_center_and_rotation():
    c = dict(size=8, reference_size=16, fov_A=8, reference_A=16)
    x = np.tile(np.arange(16)/16, (16, 1))
    f = np.zeros((1, 2, 8, 8), dtype="f")
    np.testing.assert_allclose(warp(c, x, 0, f)[0], x[4:12,4:12])
    np.testing.assert_allclose(warp(c, x, 90, f)[0], x[4:12,4:12].T)
    f[:,0] = 1
    np.testing.assert_allclose(warp(c, x, 0, f)[0], x[4:12,5:13])
    f[:,0] = 6
    with pytest.raises(IndexError):
        warp(c, x, 0, f)


def test_counts():
    c = dict(size=256, fov_A=128)
    clean = np.full((4, 256, 256), .1, dtype="f")
    a = observe(c, clean, 100, 42)
    assert abs(a.mean()-.1) < .001
    assert abs((a*25).var()-2.5) < .03
    np.testing.assert_array_equal(observe(c, clean, 100, 42), a)
    np.testing.assert_array_equal(observe(c, clean, None, 0), clean)
