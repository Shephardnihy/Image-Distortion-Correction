from math import pi

import pytest
import torch

from image_distortion_correction import (
    DisplacementConfig, JointRegistration, OptimizerConfig, RasterTiming, RegistrationConfig, raster_time,
)
from image_distortion_correction.displacement_models import FIELD_MODELS, ParameterizedField
from image_distortion_correction.losses import registration_loss


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))]


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_raster_time_and_physical_vibration_phase():
    y = torch.arange(3.0)[:, None]
    x = torch.arange(5.0)
    torch.testing.assert_close(raster_time(y, x, (3, 5)), torch.arange(15.0).reshape(3, 5) / 14)
    timing = RasterTiming(dwell=0.001, flyback=0.003)
    time = y * 0.008 + x * 0.001
    torch.testing.assert_close(raster_time(y, x, (3, 5), timing), time)
    config = DisplacementConfig(
        model="temporal_fourier", timing=timing, vibration_frequencies=(100,), temporal_controls=4,
    )
    model = ParameterizedField(config, (3, 5), x)
    params = model.initial(1)
    params[0, 8] = 1
    torch.testing.assert_close(model.sampler((3, 5))(params)[0, 0], (2 * pi * 100 * time).sin())


def test_four_control_spline_has_bernstein_basis_and_preserves_pixel_scale():
    shape = (5, 9)
    config = DisplacementConfig(model="temporal_bspline", temporal_controls=4)
    model = ParameterizedField(config, shape, torch.empty(0))
    parameters = model.initial(1)
    parameters[0, 2] = 1
    t = torch.linspace(0, 1, 45).reshape(shape)
    result = model.sampler(shape)(parameters)[0, 0]
    torch.testing.assert_close(result, 3 * t * (1 - t).square())
    torch.testing.assert_close(model.sampler((3, 5))(parameters)[0, 0], 0.5 * result[::2, ::2])


def test_dense_hybrid_adds_dense_residual_and_penalty():
    config = DisplacementConfig(model="hybrid", hybrid_residual="dense", hybrid_penalty=0.5)
    model = ParameterizedField(config, (3, 5), torch.empty(0))
    params = model.initial(1)
    params[0, -1] = 2
    assert model.sampler((3, 5))(params)[0, 1, -1, -1] == 2
    assert model.parameter_count == model.smooth_count + 30
    torch.testing.assert_close(model.penalty(params), torch.tensor([2 / 30]))


def test_temporal_gaussian_centers_and_widths_have_gradients():
    config = DisplacementConfig(model="temporal_gaussian", temporal_controls=4)
    model = ParameterizedField(config, (7, 9), torch.empty(0))
    params = model.initial(1)
    params[0, 2] = 1
    params.requires_grad_()
    sampler = model.sampler((7, 9))
    grad, = torch.autograd.grad(sampler(params)[0, 0, 2, 1], params)
    assert grad[0, 2].abs() > 0
    assert grad[0, 9].abs() > 0
    assert grad[0, 13].abs() > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("model", FIELD_MODELS)
def test_models_fit_known_raster_distortion(device, model):
    y, x = torch.meshgrid(
        torch.arange(24.0, device=device), torch.arange(32.0, device=device), indexing="ij",
    )
    shift = 1.25 + 0.35 * (y / 23 * (2 * pi)).sin()

    def specimen(x):
        return (0.38 * x + 0.25 * y).sin() + (0.26 * x - 0.51 * y).cos() + 0.3 * (0.81 * x).sin()

    target, moving = specimen(x)[None, None], specimen(x - shift)[None, None]
    frames = torch.cat((target, moving))
    expected = torch.stack((shift, torch.zeros_like(shift)))[None]
    config = RegistrationConfig(
        displacement=DisplacementConfig(model=model),
        accumulate=False, extra_stages=0, reduce_deformations=False, levels=((12, 16), (24, 32)),
        optimizer=OptimizerConfig(iterations=30), regularization=6.0,
    )
    result = JointRegistration(config).fit(frames, return_aligned=True)
    field = result.displacements[1:]
    baseline = registration_loss(target, moving, torch.zeros_like(field), 0)
    fitted = registration_loss(target, moving, field, 0)
    assert (field - expected).norm(dim=1).mean() < 0.55
    assert fitted.similarity < baseline.similarity - 0.08
    assert torch.count_nonzero(result.displacements[0]) == 0
    assert result.aligned_frames.shape == frames.shape
    assert result.diagnostics[-1].parameters_per_frame > 0
    assert (result.peak_gpu_bytes is not None) == (device == "cuda")


def test_parameterized_weak_gradient_and_shared_bias():
    y, x = torch.meshgrid(torch.arange(8.0), torch.arange(8.0), indexing="ij")
    frames = torch.stack(((x + y).sin(), (x + y - 0.4).sin()))[:, None]
    config = RegistrationConfig(
        displacement=DisplacementConfig(model="hybrid"), initial_reference="mean",
        discretization="quocmesh", quocmesh_weak_gradient=True,
        accumulate=False, extra_stages=0, levels=((8, 8),),
        optimizer=OptimizerConfig(iterations=2, reference_schedule=True),
    )
    result = JointRegistration(config).fit(frames)
    assert torch.isfinite(result.bias_corrected_fields).all()
    assert [level.operation for level in result.diagnostics] == ["direct", "shared"]
    assert result.diagnostics[0].history.objective[-1][0] < result.diagnostics[0].history.objective[0][0]
