import numpy as np
import pytest
from scipy.ndimage import map_coordinates
import torch

from image_distortion_correction import JointRegistration, OptimizerConfig, RegistrationConfig, predict_fields
from image_distortion_correction.bias_correction import reduce_bias
from image_distortion_correction.deformation import compose, normalized_to_pixels, pull, resize_field
from image_distortion_correction.losses import dirichlet, registration_loss
from image_distortion_correction.reconstruction import registration_target, wrapper_reconstruction


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))]


@pytest.fixture(scope="module", autouse=True)
def limit_tiny_cpu_jobs():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.mark.parametrize("device", DEVICES)
def test_pull_composition_and_scaling(device):
    h, w = 11, 17
    y, x = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=device),
        torch.arange(w, dtype=torch.float32, device=device), indexing="ij",
    )
    ramp = (x + 4 * y)[None, None]
    zero = torch.zeros((1, 2, h, w), device=device)
    identity, valid = pull(ramp, zero)
    torch.testing.assert_close(identity, ramp)
    assert valid.all()
    a, b = zero.clone(), zero.clone()
    a[:, 0] = 1
    a[:, 1] = -1
    b[:, 1] = x * 0.1
    shifted, valid = pull(ramp, a)
    torch.testing.assert_close(shifted[valid], (ramp - 3)[valid])
    assert not valid[..., 0, :].any()
    assert not valid[..., -1].any()
    assert not torch.allclose(compose(a, b), compose(b, a))
    torch.testing.assert_close(compose(b, a)[:, 1, 3, 4], torch.tensor([-0.5], device=device))
    new = resize_field(a, (6, 5))
    torch.testing.assert_close(new[0, :, 2, 3], torch.tensor([0.25, -0.5], device=device))
    torch.testing.assert_close(normalized_to_pixels(a / (w - 1)), a)


@pytest.mark.parametrize("device", DEVICES)
def test_scipy_rounding_and_padded_mean(device):
    image = np.arange(1, 21, dtype=np.float32).reshape(4, 5)
    offset = np.zeros((2, *image.shape), dtype=np.float32)
    offset[0] = [-0.24, 0.5, -0.5, np.nextafter(np.float32(0.5), np.float32(0)), 0.24]
    offset[1, 0, 2] = -0.01
    offset[1, 2, 3] = 1.0
    expected = map_coordinates(
        image, np.mgrid[:4, :5].astype(np.float64) + offset[::-1], order=0, mode="constant",
    )
    stack = torch.from_numpy(np.stack([image, image]))[:, None].to(device)
    fields = torch.from_numpy(np.stack([offset, np.zeros_like(offset)])).to(device)
    mean, counts, aligned = wrapper_reconstruction(stack, fields, batch_size=1, return_aligned=True)
    np.testing.assert_array_equal(aligned[0, 0].cpu().numpy(), expected)
    np.testing.assert_array_equal(mean[0, 0].cpu().numpy(), (expected + image) / 2)
    assert counts[0, 0, 0, 0] == 1 and counts[0, 0, 1, 1] == 2


@pytest.mark.parametrize("discretization", ["overlap", "quocmesh"])
def test_discrete_energy_gradient(discretization):
    generator = torch.Generator().manual_seed(1234)
    inputs = torch.rand((2, 1, 9, 11), generator=generator)
    cand = torch.full((1, 2, 9, 11), 0.23, requires_grad=True)
    direction = torch.randn(cand.shape, generator=generator) * 0.1
    objective = lambda phi: registration_loss(inputs[:1], inputs[1:], phi, 2, ncc=discretization).total.sum()
    gradient, = torch.autograd.grad(objective(cand), cand)
    eps = 0.005
    finite_difference = (objective(cand + eps * direction) - objective(cand - eps * direction)) / (2 * eps)
    torch.testing.assert_close((gradient * direction).sum(), finite_difference, atol=4e-5, rtol=0.008)

    affine = torch.zeros_like(cand)
    affine[:, 0] = torch.arange(11) * 1.5
    affine[:, 1] = torch.arange(9)[:, None] * 2
    exact_integral = (1.5**2 + 2**2) * 8 / 10
    torch.testing.assert_close(dirichlet(affine), torch.tensor([exact_integral]))
    assert not registration_loss(inputs[:1] * 0, inputs[1:], cand, 2, ncc=discretization).valid.item()
    assert not registration_loss(inputs[:1], inputs[1:], cand.detach() + 100, 2, ncc=discretization).valid.item()


@pytest.mark.parametrize("device", DEVICES)
def test_bias_and_exact_even_median(device):
    offsets = torch.ones((3, 2, 13, 17), device=device)
    offsets[:, 0] *= 2
    reduced, log = reduce_bias(offsets, batch_size=2, optimizer=OptimizerConfig(iterations=12))
    composed = compose(offsets, reduced)
    torch.testing.assert_close(composed[..., 3:-3, 3:-3], torch.zeros_like(composed[..., 3:-3, 3:-3]), atol=3e-5, rtol=0)
    assert log.objective[-1][0] < log.objective[0][0]

    images = torch.full((4, 1, 5, 6), 7.0, device=device)
    images[1], images[2], images[3] = 1, 11, 9
    fields = torch.zeros_like(images).expand(-1, 2, -1, -1).clone()
    fields[3, 0, 0, 0] = -1
    mean, median, counts = registration_target(
        images, fields, fields[:1], batch_size=2, tile_rows=2, apply_shared_first=False,
    )
    assert float(median[..., 0, 0].item()) == 7
    assert float(median[..., 1, 0].item()) == 8
    assert int(counts[..., 0, 0].item()) == 3
    assert float(mean[..., 1, 0].item()) == 7


@pytest.mark.parametrize("device", DEVICES)
def test_joint_registration_predictor_and_batch_equivalence(device):
    h, w = 24, 28
    y, x = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij",
    )
    image = torch.exp(-((x - 12).square() + (y - 11).square()) / 35)
    image += 0.7 * torch.exp(-((x - 18).square() + (y - 4).square()) / 8)
    images = torch.stack((image, image.roll((1, 2), (0, 1)), image.roll((0, -1), (0, 1))))[:, None]
    kwargs = {
        "regularization": 2.0, "extra_stages": 2, "extra_stages_lambda_factor": 0.1,
        "levels": ((12, 14), (24, 28)), "optimizer": OptimizerConfig(iterations=18),
    }
    solver = JointRegistration(RegistrationConfig(batch_size=2, **kwargs))
    updates = []
    baseline = solver.fit(images, return_aligned=True, level_callback=updates.append)
    assert tuple(updates) == baseline.diagnostics
    assert [level.stage for level in updates if level.operation == "shared"] == [1, 2, 3]

    def zeros(target, selected_frames, initial):
        assert initial is not None
        return torch.zeros_like(initial)

    equivalent = JointRegistration(RegistrationConfig(batch_size=1, **kwargs)).fit(
        images, predictor=zeros, predictor_mode="residual",
    )
    assert [stage.regularization_weight for stage in baseline.stages] == [2.0, 0.2, 0.2]
    assert (baseline.peak_gpu_bytes is not None) == (device == "cuda")
    torch.testing.assert_close(equivalent.displacements, baseline.displacements, atol=0.003, rtol=0)
    torch.testing.assert_close(baseline.aligned_frames.mean(dim=0, keepdim=True), baseline.reconstruction)
    assert len(baseline.diagnostics) > 0
    assert all(item.history.stop_reason for item in baseline.diagnostics)
    shifted = baseline.displacements[1, :, 6:-6, 6:-6].mean(dim=(1, 2))
    assert shifted[0] > 0.9 and shifted[1] > 0.4
    with pytest.raises(ValueError, match="existing displacement"):
        predict_fields(zeros, "residual", images[:1], images)


def test_aligned_config_and_fit_override():
    frames = torch.rand(2, 1, 8, 8)
    solver = JointRegistration(RegistrationConfig(
        return_aligned=True, extra_stages=0, optimizer=OptimizerConfig(iterations=1),
    ))
    result = solver.fit(frames)
    assert result.displacement is result.displacements
    assert result.aligned_frames.shape == frames.shape
    torch.testing.assert_close(result.aligned_frames.mean(0, keepdim=True), result.reconstruction)
    assert solver.fit(frames, return_aligned=False).aligned_frames is None
