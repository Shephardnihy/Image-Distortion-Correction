import torch

from image_distortion_correction.shared_row import SharedRowINR


def test_shared_row_bands_and_gradients():
    torch.manual_seed(42)
    model = SharedRowINR(5, 128, depths=(1, 3), ranks=(4, 6), split=8, ceiling=40)
    low, high = model.bases()
    basis = torch.cat([low, high], 1)
    torch.testing.assert_close(basis.T @ basis / 128, torch.eye(10), atol=2e-6, rtol=0)
    for b, band in [(low, model.low), (high, model.high)]:
        torch.testing.assert_close(band @ (band.T @ b), b, atol=3e-6, rtol=1e-5)
    with torch.no_grad():
        for w in model.weights:
            w.normal_()
    dx = sum(model())
    assert dx.mean(0).abs().max() < 1e-5
    assert dx.mean(1).abs().max() < 1e-5
    (dx - torch.randn_like(dx)).square().mean().backward()
    for p in model.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
