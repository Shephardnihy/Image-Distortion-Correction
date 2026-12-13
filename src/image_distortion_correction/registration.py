"""Joint coarse-to-fine registration of repeated scans of a static specimen."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import isfinite
from time import perf_counter
from typing import Literal

import torch
from torch import Tensor

from .bias_correction import reduce_bias
from .deformation import compose, resize_field
from .displacement_models import DisplacementConfig, ParameterizedField
from .losses import GaussGrid, registration_loss, weak_ncc_value_grad
from .optimization import OptimizationHistory, OptimizerConfig, minimize, screened_laplacian
from .pyramid import default_levels, image_pyramid, preprocess, restrict_field
from .reconstruction import registration_target, wrapper_reconstruction

Predictor = Callable[[Tensor, Tensor, Tensor | None], Tensor]


@dataclass(frozen=True)
class RegistrationConfig:
    regularization: float = 20.0
    level_lambda_factor: float = 1.0
    extra_stages: int = 2
    extra_stages_lambda_factor: float = 0.1
    levels: tuple[tuple[int, int], ...] | None = None
    refine_levels: tuple[tuple[int, int], ...] | None = None
    accumulate: bool = True
    reuse_adjacent: bool = True
    median_target: bool = True
    reduce_deformations: bool = True
    normalize: bool = True
    normalize_min_to_zero: bool = True
    saturation_percent: float | None = 0.15
    pre_smooth_sigma: float = 0.0
    min_overlap: float = 0.5
    discretization: Literal["overlap", "quocmesh"] = "overlap"
    quocmesh_weak_gradient: bool = False
    batch_size: int = 4
    tile_rows: int = 32
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    initial_reference: Literal["first", "mean"] = "first"
    return_aligned: bool = False
    displacement: DisplacementConfig = field(default_factory=DisplacementConfig)

    def __post_init__(self):
        if self.initial_reference not in {"first", "mean"}:
            raise ValueError("initial_reference must be 'first' or 'mean'.")
        if self.extra_stages < 0 or min(self.batch_size, self.tile_rows) < 1:
            raise ValueError("Invalid stage count, batch size, or tile size.")
        if not all(isfinite(value) and value >= 0 for value in (
            self.regularization, self.level_lambda_factor, self.extra_stages_lambda_factor,
            self.pre_smooth_sigma,
        )):
            raise ValueError("Regularization factors and smoothing must be finite and nonnegative.")
        if self.saturation_percent is not None and not 0 <= self.saturation_percent < 100:
            raise ValueError("Saturation must be a percentage from 0 up to 100.")
        if not 0 < self.min_overlap <= 1:
            raise ValueError("Minimum overlap must be in (0, 1].")
        if self.discretization not in {"overlap", "quocmesh"}:
            raise ValueError(f"Unknown discretization {self.discretization!r}.")
        if self.quocmesh_weak_gradient and self.discretization != "quocmesh":
            raise ValueError("The weak-form gradient uses the QuOcMesh NCC discretization.")


@dataclass
class LevelDiagnostics:
    stage: int
    operation: str
    frame_indices: tuple[int, ...]
    size: tuple[int, int]
    regularization_weight: float
    history: OptimizationHistory
    parameters_per_frame: int | None = None


@dataclass
class StageResult:
    regularization_weight: float
    fields: Tensor
    shared: Tensor
    target: Tensor
    mean: Tensor
    median: Tensor
    valid_counts: Tensor


@dataclass
class RegistrationResult:
    reconstruction: Tensor
    displacements: Tensor
    valid_counts: Tensor
    aligned_frames: Tensor | None
    stages: tuple[StageResult, ...]
    diagnostics: tuple[LevelDiagnostics, ...]
    elapsed_seconds: float
    peak_gpu_bytes: int | None

    @property
    def displacement(self) -> Tensor:
        """Alias for displacements, shaped [N,2,H,W] in pixels."""
        return self.displacements

    @property
    def raw_fields(self) -> Tensor:
        """Final per-frame fields used for the wrapper reconstruction."""
        return self.displacements

    @property
    def shared_correction(self) -> Tensor:
        return self.stages[-1].shared

    @property
    def bias_corrected_fields(self) -> Tensor:
        """Compose the final raw maps after the shared map for diagnostic use."""
        return compose(self.displacements, self.shared_correction)


def predict_fields(
    predictor: Predictor,
    mode: Literal["absolute", "residual"],
    target: Tensor,
    frames: Tensor,
    existing: Tensor | None = None,
) -> Tensor:
    """Get absolute offsets or evaluate existing ∘ predicted_residual on the target grid."""
    if mode not in {"absolute", "residual"}:
        raise ValueError("Predictor mode must be absolute or residual.")
    if mode == "residual" and existing is None:
        raise ValueError("Residual predictors require an existing displacement.")
    with torch.no_grad():
        predicted = predictor(target, frames, existing)
        shape = (frames.shape[0], 2, *frames.shape[-2:])
        if (
            not isinstance(predicted, Tensor) or predicted.shape != shape
            or predicted.dtype != torch.float32 or predicted.device != frames.device
            or not predicted.isfinite().all()
        ):
            raise ValueError(f"Predictor must return finite Float32 pixels with shape {shape} on the input device.")
        if mode == "absolute":
            return predicted.detach()
        return compose(existing, predicted) if predicted.any() else existing.detach()


class JointRegistration:
    def __init__(
        self,
        config: RegistrationConfig | None = None,
        *,
        device: str | torch.device | None = None,
    ):
        self.config = config or RegistrationConfig()
        self.device = device

    def fit(
        self,
        images: Tensor,
        *,
        registration_images: Tensor | None = None,
        return_aligned: bool | None = None,
        predictor: Predictor | None = None,
        predictor_mode: Literal["absolute", "residual"] | None = None,
        stage_callback: Callable[[int, StageResult], None] | None = None,
        level_callback: Callable[[LevelDiagnostics], None] | None = None,
    ) -> RegistrationResult:
        """Register a Float32 [N,1,H,W] stack and average the original intensities.

        Supply the TIFF values as registration_images when reproducing pyMatchSeries.
        An explicit return_aligned overrides the configuration for this call.
        A predictor, when supplied, initializes refinements in the chosen mode.
        level_callback receives each completed level and shared correction in order.
        """
        if return_aligned is None:
            return_aligned = self.config.return_aligned
        if (predictor is None) != (predictor_mode is None):
            raise ValueError("A predictor and an explicit predictor mode are required together.")
        if images.ndim != 4 or images.shape[1] != 1 or images.shape[0] < 1:
            raise ValueError("Images must have shape [N,1,H,W], with at least one frame.")
        if min(images.shape[-2:]) < 2 or images.dtype != torch.float32:
            raise ValueError("Images must be Float32 with at least two pixels along each axis.")
        if registration_images is None:
            registration_images = images
        if registration_images.shape != images.shape or registration_images.dtype != torch.float32:
            raise ValueError("Registration images must be Float32 and match the image stack.")
        started = perf_counter()
        device = torch.device(self.device) if self.device is not None else images.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        images = images.detach().to(device)
        source = registration_images.detach().to(device)
        if not images.isfinite().all() or not source.isfinite().all():
            raise ValueError("Input images must contain finite intensities.")
        count, _, h, w = images.shape
        shape = h, w
        config = self.config
        levels = config.levels or default_levels(shape)
        refinements = config.refine_levels or levels[-2:]
        self._validate_levels(levels, shape)
        self._validate_levels(refinements, shape)
        all_levels = tuple(sorted(set(levels + refinements)))
        is_cpp = config.discretization == "quocmesh"
        field_model = None
        if config.displacement.model != "dense":
            field_model = ParameterizedField(config.displacement, shape, source)
        parameter_optimizer = replace(config.optimizer, reference_schedule=False)

        def prepare(batch: Tensor) -> Tensor:
            return preprocess(
                batch, saturation=config.saturation_percent, normalize=config.normalize,
                normalize_min_to_zero=config.normalize_min_to_zero, smooth_sigma=config.pre_smooth_sigma,
            )

        normalized = torch.cat([prepare(chunk) for chunk in source.split(config.batch_size)])
        stack_pyramid = image_pyramid(normalized, all_levels, cell_centered=is_cpp)
        diagnostics: list[LevelDiagnostics] = []

        def record(level: LevelDiagnostics) -> None:
            diagnostics.append(level)
            if level_callback is not None:
                level_callback(level)

        stages: list[StageResult] = []
        zero = source.new_zeros((1, 2, h, w))
        target = prepare(source.mean(0, keepdim=True)) if config.initial_reference == "mean" else normalized[:1]
        adjacent = None

        for stage_index in range(config.extra_stages + 1):
            stage_number = stage_index + 1
            fixed_first = stage_index == 0 and config.initial_reference == "first"
            weight = config.regularization * (config.extra_stages_lambda_factor if stage_index else 1)
            stage_images = image_pyramid(target, all_levels, cell_centered=is_cpp)
            stage_fields = zero.expand(count, -1, -1, -1).clone()

            def solve(
                indices: tuple[int, ...],
                initialization: Tensor,
                sizes: tuple[tuple[int, int], ...],
                operation: str,
            ) -> Tensor:
                offsets = restrict_field(initialization, sizes[0]) if is_cpp else initialization
                base = offsets
                parameters = field_model.initial(len(indices)) if field_model is not None else None
                frame_range = slice(indices[0], indices[-1] + 1)
                for size in sizes:
                    offsets = resize_field(offsets, size)
                    reference = stage_images[size]
                    if operation == "adjacent":
                        reference = stack_pyramid[size][frame_range.start - 1:frame_range.stop - 1]
                    moving = stack_pyramid[size][frame_range]
                    steps_from_full = len(all_levels) - 1 - all_levels.index(size)
                    level_weight = weight * config.level_lambda_factor**steps_from_full
                    value_grad = None
                    if config.quocmesh_weak_gradient:
                        quadrature = GaussGrid.from_field(offsets)

                        def value_grad(current: Tensor):
                            return weak_ncc_value_grad(
                                reference, moving, current, level_weight,
                                quadrature=quadrature, min_overlap=config.min_overlap,
                            )

                    def objective(current: Tensor):
                        return registration_loss(
                            reference, moving, current, level_weight,
                            min_overlap=config.min_overlap, ncc=config.discretization,
                        )

                    if field_model is None:
                        offsets, trace = minimize(
                            offsets, objective, config.optimizer,
                            precondition=screened_laplacian(offsets, level_weight), value_grad=value_grad,
                        )
                        parameter_count = 2 * size[0] * size[1]
                    else:
                        level_base = resize_field(base, size)
                        sample = field_model.sampler(size)

                        def decode(current: Tensor) -> Tensor:
                            return level_base + sample(current)

                        def parameter_objective(current: Tensor):
                            terms = objective(decode(current))
                            penalty = field_model.penalty(current)
                            terms.total = terms.total + penalty
                            terms.regularization = terms.regularization + penalty
                            return terms

                        parameter_value_grad = None
                        if value_grad is not None:
                            def parameter_value_grad(current: Tensor):
                                with torch.enable_grad():
                                    current = current.detach().requires_grad_()
                                    decoded = decode(current)
                                    penalty = field_model.penalty(current)
                                    terms, derivative = value_grad(decoded)
                                    energy = (decoded * derivative).sum() + penalty.sum()
                                    gradient, = torch.autograd.grad(energy, current)
                                return replace(
                                    terms, total=terms.total + penalty.detach(),
                                    regularization=terms.regularization + penalty.detach(),
                                ), gradient

                        parameters, trace = minimize(
                            parameters, parameter_objective, parameter_optimizer,
                            precondition=field_model.precondition, value_grad=parameter_value_grad,
                        )
                        offsets = decode(parameters)
                        parameter_count = field_model.parameter_count

                    record(LevelDiagnostics(
                        stage_number, operation, indices, size, level_weight, trace, parameter_count,
                    ))
                return resize_field(offsets, shape)

            if config.accumulate and (adjacent is None or not config.reuse_adjacent):
                adjacent = torch.empty_like(stage_fields[1:])
                for start in range(1, count, config.batch_size):
                    indices = tuple(range(start, min(start + config.batch_size, count)))
                    adjacent[start - 1:indices[-1]] = solve(
                        indices, zero.expand(len(indices), -1, -1, -1), levels, "adjacent",
                    )

            def initialize(indices: tuple[int, ...], current: Tensor) -> Tensor:
                if predictor is None:
                    return current
                return predict_fields(
                    predictor, predictor_mode, target,
                    normalized[indices[0]:indices[-1] + 1], current,
                )

            first_initialization = zero
            if stage_index and config.reduce_deformations:
                previous = stages[-1]
                first_initialization = compose(previous.fields[:1], previous.shared, harmonic=is_cpp)
            if not fixed_first and config.accumulate:
                stage_fields[:1] = solve((0,), initialize((0,), first_initialization), levels, "initial")
            if config.accumulate:
                for index in range(1, count):
                    initial = compose(
                        adjacent[index - 1:index], stage_fields[index - 1:index], harmonic=is_cpp,
                    )
                    indices = (index,)
                    prediction = initialize(indices, initial)
                    if fixed_first and index == 1:
                        if predictor is None or torch.equal(initial, prediction):
                            stage_fields[index:index + 1] = initial
                            continue
                    stage_fields[index:index + 1] = solve(indices, prediction, refinements, "refinement")
            else:
                for start in range(int(fixed_first), count, config.batch_size):
                    indices = tuple(range(start, min(start + config.batch_size, count)))
                    initial = zero.expand(len(indices), -1, -1, -1)
                    if start == 0:
                        initial = torch.cat((first_initialization, initial[1:]))
                    stage_fields[start:indices[-1] + 1] = solve(
                        indices, initialize(indices, initial), levels, "direct",
                    )

            # The C++ stage-one target is outside its template list. Its
            # zero field occupies index zero in the wrapper-order result.
            skip_reference = is_cpp and fixed_first and count > 1
            included = slice(int(skip_reference), count)
            active_fields = stage_fields[included]
            shared = zero
            if config.reduce_deformations and count > 1:
                shared, trace = reduce_bias(
                    active_fields, batch_size=config.batch_size, optimizer=config.optimizer,
                    min_overlap=config.min_overlap, ncc=config.discretization,
                    quadrature=config.quocmesh_weak_gradient,
                )
                record(LevelDiagnostics(
                    stage_number, "shared", tuple(range(count)[included]), shape, 0, trace,
                    2 * shape[0] * shape[1],
                ))

            average_fields = active_fields
            if config.reduce_deformations and not is_cpp:
                average_fields = torch.cat([
                    compose(chunk, shared) for chunk in active_fields.split(config.batch_size)
                ])
            mean, median, coverage = registration_target(
                source[included], average_fields, shared,
                batch_size=config.batch_size, tile_rows=config.tile_rows,
                apply_shared_first=is_cpp and config.reduce_deformations,
            )
            stage = StageResult(weight, stage_fields, shared, target, mean, median, coverage)
            stages.append(stage)
            if stage_callback is not None:
                stage_callback(stage_number, stage)
            target = prepare(median if config.median_target else mean)

        reconstruction, valid_counts, aligned = wrapper_reconstruction(
            images, stages[-1].fields, batch_size=config.batch_size, return_aligned=return_aligned,
        )
        peak = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
        return RegistrationResult(
            reconstruction, stages[-1].fields, valid_counts, aligned, tuple(stages),
            tuple(diagnostics), perf_counter() - started, peak,
        )

    @staticmethod
    def _validate_levels(levels: tuple[tuple[int, int], ...], size: tuple[int, int]) -> None:
        if not levels or min(map(min, levels)) < 2 or levels[-1] != size:
            raise ValueError("Pyramid levels must end at the input size and use dimensions of at least two.")
        for (a, b), (c, d) in zip(levels, levels[1:]):
            if (a, b) == (c, d) or a > c or b > d:
                raise ValueError("Pyramid sizes must increase from coarse to fine.")
