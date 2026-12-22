import pytest
import torch

from image_distortion_correction.jitter import JitterSpecimen, WaveletJitter, db4_details


def test_db4_interior():
    basis, counts = db4_details(193)
    assert len(counts) == 4 and len(basis) == sum(counts)
    torch.testing.assert_close(basis @ basis.T, torch.eye(len(basis), dtype=basis.dtype))
    for power in range(4):
        assert (basis @ torch.linspace(-1, 1, 193, dtype=basis.dtype)**power).abs().max() < 1e-9
    with pytest.raises(ValueError):
        db4_details(80)


def test_group_update():
    model = WaveletJitter(3, 192)
    model.restart()
    grad = torch.zeros_like(model.coeff)
    grad[:, 0, 0] = torch.tensor([3., 4.])
    grad[:, 1, 0] = .1
    model.coeff.grad = -grad / (3 * 192)
    model.step(1., 1.)
    torch.testing.assert_close(model.coeff[:, 0, 0], torch.tensor([2.4, 3.2]))
    assert model.coeff[:, 1:].count_nonzero() == 0
    assert model().mean(1).abs().max() < 1e-6


def test_injected_burst():
    # Frozen known neural specimen. Inject an off-basis damped burst and noise.
    torch.manual_seed(7)
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = JitterSpecimen(3, 192, 32)
        model.requires_grad_(False)
        model.jitter.requires_grad_(True)
        f, r, c = torch.cartesian_prod(torch.arange(3), torch.arange(192), torch.arange(32)).T
        t = torch.arange(192) - 75
        burst = (t >= 0) * torch.exp(-t.clamp_min(0)/12) * torch.sin(t*1.6)
        truth = torch.zeros(2, 3, 192)
        truth[:, 0] = torch.tensor([[.35], [-.14]]) * burst
        truth -= truth.mean(1, keepdim=True)
        for target in (torch.zeros_like(truth), truth):
            model.jitter.coeff.detach().zero_()
            model.jitter.restart()
            xy = torch.stack((c, r), 1) + target[:, f, r].T
            data = model.net.specimen(xy) + .005 * torch.randn(len(f))
            for _ in range(60):
                pred, field, _ = model(f, r, c)
                (pred-data).square().mean().backward()
                model.jitter.step(2., .00045)
            error = (model.jitter().detach()-target).square().mean().sqrt()
            print("Injected RMS, recovered error", target.square().mean().sqrt().item(), error.item())
            assert error < (.5*target.square().mean().sqrt() if target.any() else .002)
    finally:
        torch.set_num_threads(old)

