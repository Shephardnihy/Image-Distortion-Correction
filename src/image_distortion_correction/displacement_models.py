"""Per-stack displacement parameterizations evaluated on the existing pull grid."""

from dataclasses import dataclass
from math import isfinite, sqrt, tau
from typing import Literal, get_args

import torch
from torch import Tensor
from torch.nn.functional import interpolate
from torch.utils.checkpoint import checkpoint

FieldModel = Literal[
    "dense", "rigid_line", "affine_line", "temporal_bspline", "temporal_fourier",
    "temporal_siren", "spatial_idir", "temporal_gaussian", "spatial_gaussian", "hybrid",
]
FIELD_MODELS = get_args(FieldModel)


@dataclass(frozen=True)
class RasterTiming:
    """Forward raster timing in seconds, including inter-line flyback."""

    dwell: float
    flyback: float = 0.0

    def __post_init__(self):
        if not isfinite(self.dwell) or self.dwell <= 0:
            raise ValueError("Pixel dwell must be finite and positive.")
        if not isfinite(self.flyback) or self.flyback < 0:
            raise ValueError("Line flyback must be finite and nonnegative.")

    def line_period(self, width: int) -> float:
        return width * self.dwell + self.flyback


@dataclass(frozen=True)
class DisplacementConfig:
    model: FieldModel = "dense"
    timing: RasterTiming | None = None
    temporal_controls: int = 12
    vibration_frequencies: tuple[float, ...] | None = None
    gaussian_grid: tuple[int, int] = (8, 8)
    gaussian_width: float = 1.0
    siren_width: int = 16
    siren_frequency: float = 12.0
    siren_seed: int = 0
    hybrid_residual: Literal["line", "dense"] = "line"
    hybrid_penalty: float = 0.01

    def __post_init__(self):
        if self.model not in FIELD_MODELS:
            raise ValueError(f"Unknown displacement model {self.model!r}.")
        if self.temporal_controls < 4 or self.siren_width < 1:
            raise ValueError("Use at least four temporal controls and one SIREN unit.")
        if len(self.gaussian_grid) != 2 or min(self.gaussian_grid) < 2:
            raise ValueError("The spatial Gaussian grid must have at least two centers along each axis.")
        if not all(isfinite(v) and v > 0 for v in (self.gaussian_width, self.siren_frequency)):
            raise ValueError("Gaussian width and SIREN frequency must be finite and positive.")
        if self.vibration_frequencies is not None and (
            not self.vibration_frequencies
            or any(not isfinite(v) or v <= 0 for v in self.vibration_frequencies)
            or len(set(self.vibration_frequencies)) != len(self.vibration_frequencies)
        ):
            raise ValueError("Vibration frequencies must be distinct, finite and positive.")
        if self.hybrid_residual not in {"line", "dense"}:
            raise ValueError("Hybrid residual must be 'line' or 'dense'.")
        if not isfinite(self.hybrid_penalty) or self.hybrid_penalty < 0:
            raise ValueError("Hybrid penalty must be finite and nonnegative.")


def raster_time(
    y: Tensor, x: Tensor, shape: tuple[int, int], timing: RasterTiming | None = None,
) -> Tensor:
    """Return sample times for full-resolution pixel coordinates, in seconds or [0,1]."""
    h, w = shape
    if timing is None:
        return (y * w + x) / (h * w - 1)
    return y * timing.line_period(w) + x * timing.dwell


def _gaussians(coordinates: Tensor, count: int, width: float) -> Tensor:
    # Width is in center spacings. Softmax implements normalized Gaussian weights.
    centers = torch.arange(count, device=coordinates.device, dtype=coordinates.dtype)
    distance = (coordinates.unsqueeze(-1) * (count - 1) - centers) / width
    return (-0.5 * distance.square()).softmax(dim=-1)


def _spline_coordinates(time: Tensor, count: int) -> tuple[Tensor, Tensor]:
    # The repeated boundary knots of an open uniform cubic B-spline are handled
    # by de Boor's basis recurrence. Four neighboring coefficients are active.
    interior = torch.arange(1, count - 3, device=time.device, dtype=time.dtype) / (count - 3)
    knots = torch.cat((time.new_zeros(4), interior, time.new_ones(4)))
    span = (time * (count - 3)).floor().long().clamp(0, count - 4) + 3
    basis = [torch.ones_like(time)]
    for degree in range(1, 4):
        updated = []
        carried = torch.zeros_like(time)
        for index in range(degree):
            left = time - knots[span - degree + index + 1]
            right = knots[span + index + 1] - time
            value = basis[index] / (left + right)
            updated.append(carried + right * value)
            carried = left * value
        basis = updated + [carried]
    indices = span.unsqueeze(-1) + torch.arange(-3, 1, device=time.device)
    return indices, torch.stack(basis, dim=-1)


class ParameterizedField:
    """Full-resolution parameters, sampled at any align-corners pyramid grid."""

    def __init__(self, config: DisplacementConfig, shape: tuple[int, int], like: Tensor):
        self.config = config
        self.shape = shape
        self.model = config.model
        self.like = like
        h, _ = shape
        self.frequencies = config.vibration_frequencies or (1.0, 2.0, 4.0, 8.0)
        if self.model in {"temporal_fourier", "hybrid"}:
            duration = raster_time(like.new_tensor(h - 1), like.new_tensor(shape[1] - 1), shape, config.timing)
            harmonics = like.new_tensor(self.frequencies)
            self.angular = harmonics * tau
            if config.vibration_frequencies is not None and config.timing is not None:
                self.angular = self.angular * duration

        width = config.siren_width
        self.input_dim = 1 if self.model == "temporal_siren" else 2
        self.siren_shapes = ((self.input_dim, width), (width, width), (width, 2))
        counts = {
            "rigid_line": h * 2,
            "affine_line": h * 4,
            "temporal_bspline": config.temporal_controls * 2,
            "temporal_fourier": (config.temporal_controls + 2 * len(self.frequencies)) * 2,
            "temporal_gaussian": config.temporal_controls * 4,
            "spatial_gaussian": config.gaussian_grid[0] * config.gaussian_grid[1] * 2,
            "temporal_siren": sum((i + 1) * o for i, o in self.siren_shapes),
            "spatial_idir": sum((i + 1) * o for i, o in self.siren_shapes),
        }
        self.smooth_count = counts["temporal_fourier"] if self.model == "hybrid" else counts[self.model]
        residual_count = 0
        if self.model == "hybrid":
            residual_count = h * 2 if config.hybrid_residual == "line" else h * shape[1] * 2
        self.parameter_count = self.smooth_count + residual_count

    def initial(self, batch: int) -> Tensor:
        parameters = self.like.new_zeros(self.parameter_count)
        if self.model in {"temporal_siren", "spatial_idir"}:
            generator = torch.Generator(device="cpu").manual_seed(self.config.siren_seed)
            start = 0
            for layer, (inputs, outputs) in enumerate(self.siren_shapes[:-1]):
                count = inputs * outputs
                bound = 1 / inputs if layer == 0 else sqrt(6 / inputs) / self.config.siren_frequency
                initialization = torch.empty(count, dtype=torch.float32).uniform_(-bound, bound, generator=generator)
                parameters[start:start + count] = initialization.to(parameters)
                start += count + outputs
        return parameters.expand(batch, -1).clone()

    def precondition(self, gradient: Tensor) -> Tensor:
        if self.model in {"rigid_line", "affine_line"}:
            factors = [1, 1, 3, 3] if self.model == "affine_line" else [1, 1]
            return (gradient.reshape(gradient.shape[0], self.shape[0], -1)
                    * gradient.new_tensor(factors) * self.shape[0]).reshape_as(gradient)
        if self.model == "hybrid":
            smooth, residual = gradient.split((self.smooth_count, self.parameter_count - self.smooth_count), dim=1)
            return torch.cat((smooth * self.config.temporal_controls, residual * self.shape[0]), dim=1)
        if self.model in {"temporal_siren", "spatial_idir"}:
            return gradient
        if self.model == "temporal_gaussian":
            return gradient * self.config.temporal_controls
        return gradient * (self.smooth_count / 2)

    def penalty(self, parameters: Tensor) -> Tensor:
        if self.model != "hybrid":
            return parameters.new_zeros(parameters.shape[0])
        return self.config.hybrid_penalty * parameters[:, self.smooth_count:].square().mean(dim=1)

    def _siren(self, parameters: Tensor, coordinates: Tensor) -> Tensor:
        values = coordinates
        start = 0
        for layer, (inputs, outputs) in enumerate(self.siren_shapes):
            end = start + inputs * outputs
            weight = parameters[:, start:end].reshape(-1, inputs, outputs)
            bias = parameters[:, end:end + outputs].unsqueeze(1)
            values = values @ weight + bias
            if layer < len(self.siren_shapes) - 1:
                values = (self.config.siren_frequency * values).sin()
            start = end + outputs
        return values

    def sampler(self, size: tuple[int, int]):
        h, w = size
        full_h, full_w = self.shape
        y = torch.linspace(0, 1, h, device=self.like.device, dtype=self.like.dtype)
        x = torch.linspace(0, 1, w, device=self.like.device, dtype=self.like.dtype)
        scale = self.like.new_tensor([(w - 1) / (full_w - 1), (h - 1) / (full_h - 1)])
        model = self.model
        config = self.config
        controls = config.temporal_controls

        def line(parameters: Tensor, affine: bool = False) -> Tensor:
            values = parameters.reshape(-1, full_h, 4 if affine else 2).transpose(1, 2)
            if h != full_h:
                values = interpolate(values, size=h, mode="linear", align_corners=True)
            values = values.transpose(1, 2).unsqueeze(2)
            if affine:
                return values[..., :2] + values[..., 2:] * (2 * x[None, None, :, None] - 1)
            return values.expand(-1, -1, w, -1)

        if model in {"rigid_line", "affine_line"}:
            def evaluate(parameters: Tensor) -> Tensor:
                return line(parameters, affine=model == "affine_line")
        elif model == "spatial_gaussian":
            gy, gx = config.gaussian_grid
            rows, columns = _gaussians(y, gy, config.gaussian_width), _gaussians(x, gx, config.gaussian_width)

            def evaluate(parameters: Tensor) -> Tensor:
                coefficients = parameters.reshape(-1, gy, gx, 2)
                return torch.einsum("yi,bijc,xj->byxc", rows, coefficients, columns)
        elif model == "spatial_idir":
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            coordinates = torch.stack((xx, yy), dim=-1).reshape(-1, 2) * 2 - 1

            def evaluate(parameters: Tensor) -> Tensor:
                return self._siren(parameters, coordinates).reshape(-1, h, w, 2)
        else:
            duration = raster_time(y.new_tensor(full_h - 1), x.new_tensor(full_w - 1), self.shape, config.timing)
            time = raster_time(y[:, None] * (full_h - 1), x * (full_w - 1), self.shape, config.timing)
            time = (time / duration).flatten()
            if model == "temporal_siren":
                coordinates = time[:, None] * 2 - 1

                def evaluate(parameters: Tensor) -> Tensor:
                    return self._siren(parameters, coordinates).reshape(-1, h, w, 2)
            elif model == "temporal_gaussian":
                t = time * (controls - 1)
                centers = torch.arange(controls, device=t.device, dtype=t.dtype)

                def gaussian_block(current: Tensor, samples: Tensor) -> Tensor:
                    amplitude, center_shift, log_width = current.split((2 * controls, controls, controls), dim=1)
                    center = centers + center_shift
                    width = log_width.clamp(-3, 3).exp() * config.gaussian_width
                    distance = (samples[None, :, None] - center[:, None]) / width[:, None]
                    weights = (-0.5 * distance.square()).softmax(dim=-1)
                    return weights @ amplitude.reshape(-1, controls, 2)

                def evaluate(parameters: Tensor) -> Tensor:
                    # Bound the largest temporary basis tensor and recompute it
                    # during backpropagation when the grid needs multiple blocks.
                    block_size = max(1, 524_288 // (parameters.shape[0] * controls))
                    blocks = t.split(block_size)
                    if len(blocks) > 1 and torch.is_grad_enabled() and parameters.requires_grad:
                        values = [
                            checkpoint(gaussian_block, parameters, block, use_reentrant=False,
                                       preserve_rng_state=False)
                            for block in blocks
                        ]
                    else:
                        values = [gaussian_block(parameters, block) for block in blocks]
                    return torch.cat(values, dim=1).reshape(-1, h, w, 2)
            else:
                indices, weights = _spline_coordinates(time, controls)
                waves = None
                if model in {"temporal_fourier", "hybrid"}:
                    phases = time[:, None] * self.angular
                    waves = torch.cat((phases.sin(), phases.cos()), dim=-1)

                def evaluate(parameters: Tensor) -> Tensor:
                    coefficients = parameters[:, :self.smooth_count].reshape(parameters.shape[0], -1, 2)
                    values = (coefficients[:, indices] * weights[..., None]).sum(dim=2)
                    if waves is not None:
                        values = values + waves @ coefficients[:, controls:]
                    values = values.reshape(-1, h, w, 2)
                    if model == "hybrid":
                        residual = parameters[:, self.smooth_count:]
                        if config.hybrid_residual == "line":
                            values = values + line(residual)
                        else:
                            field = residual.reshape(-1, 2, full_h, full_w)
                            if size != self.shape:
                                field = interpolate(field, size=size, mode="bilinear", align_corners=True)
                            values = values + field.permute(0, 2, 3, 1)
                    return values

        def sample(parameters: Tensor) -> Tensor:
            return (evaluate(parameters) * scale).permute(0, 3, 1, 2).contiguous()

        return sample
