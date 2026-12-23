"""Numerical contracts for separable motion, continuation and inversion."""
import numpy as np
import pytest
import torch
from torch.nn.functional import grid_sample

from image_distortion_correction.lowrank import SeparableMotion, invert, schedule
from image_distortion_correction.models import fit_model


def test_schedule():
    assert list(schedule(1500, 32)) == [
        (0, 100, 16, 4, 0.), (100, 300, 16, 4, .025),
        (300, 600, 4, 8, .011), (600, 1000, 1, 16, .002),
        (1000, 1500, 1, 32, .0007),
    ]
    for steps in (1, 3, 87, 1500):
        stages = list(schedule(steps, 3))
        assert stages[-1][2] == 1
        assert all(k == 3 for _, _, _, k, _ in stages)
        assert sum(j-i for i, j, *_ in stages) == steps


def test_sampled_motion_and_rank_expansion():
    with torch.random.fork_rng():
        torch.manual_seed(90)
        field = SeparableMotion(4, 6, 8, 2, "cpu")
        with torch.no_grad():
            field.y.normal_()
            field.x.normal_()
        r = torch.tensor([0, 4, 6, 12])
        c = torch.tensor([0, 7, 1, 16])
        d = field.dense(13, 17)
        assert torch.allclose(d.mean(0), torch.zeros_like(d[0]), atol=1e-6)
        samples = field(r, c, 13, 17)
        torch.testing.assert_close(samples, d[:, :, r, c])
        samples.square().mean().backward()
        assert all(p.grad.abs().sum() > 0 for p in field.parameters())
        expanded = SeparableMotion(4, 13, 17, 8, "cpu", field)
        torch.testing.assert_close(d, expanded.dense(13, 17))


def test_inverse_composition():
    y, x = torch.meshgrid(torch.arange(33), torch.arange(45), indexing="ij")
    d = torch.stack((.4*torch.sin(.3*y)+.1*x, .25*torch.cos(.3*x)-.05*y))[None]
    u = torch.from_numpy(invert(d))
    coords = torch.stack((x, y), -1)+u.movedim(1, -1)
    grid = coords*torch.tensor([2/44, 2/32])-1
    residual = u + grid_sample(d, grid, padding_mode="border", align_corners=True)
    assert residual.abs().max() < 5e-4
    d[0, 0] = -2*x
    with pytest.raises(ValueError, match="Folded"):
        invert(d)


def test_rank_validation_and_history():
    a = np.random.default_rng(30).normal(size=(2, 180, 100))
    with pytest.raises(ValueError, match="rank"):
        fit_model(a, "joint_lowrank", rank=0, device="cpu")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        result = fit_model(a, "joint_lowrank", rank=3, steps=16, device="cpu")
        c = result.curves
        assert all(len(t) == 16 for t in c.values())
        np.testing.assert_allclose(c["Specimen loss"], c["Data MSE"] + .003*c["Gradient"]
            + 3*c["Jacobian penalty"] + 2*c["Strain penalty"] + .003*c["Factor power"]
            + .0005*c["Motion power"], rtol=1e-6)
        assert np.any(result.fields)
    finally:
        torch.set_num_threads(threads)
