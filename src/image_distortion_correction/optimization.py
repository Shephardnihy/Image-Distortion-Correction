"""Batched preconditioned nonlinear conjugate gradients with Armijo backtracking."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .losses import Loss


@dataclass(frozen=True)
class OptimizerConfig:
    iterations: int = 500
    gradient_tolerance: float = 1e-6
    line_search_trials: int = 20
    initial_step: float = 1.0
    reference_schedule: bool = False

    def __post_init__(self):
        if min(self.iterations, self.line_search_trials) < 1:
            raise ValueError("Optimizer iteration limits must be positive.")
        if self.gradient_tolerance < 0 or self.initial_step <= 0:
            raise ValueError("Invalid step or gradient tolerance.")


@dataclass
class OptimizationHistory:
    objective: list[list[float]]
    similarity: list[list[float]]
    regularization: list[list[float]]
    overlap: list[list[float]]
    gradient_norm: list[list[float]]
    step: list[list[float]]
    stop_reason: list[str]


def _batch_scalar(values: Tensor, like: Tensor) -> Tensor:
    return values.reshape(-1, *([1] * (like.ndim - 1)))


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).flatten(1).sum(dim=1)


def _dct(values: Tensor) -> Tensor:
    # Reflect about cell centers in Fourier space using the even/odd
    # permutation, so the FFT length stays equal to the grid dimension.
    n = values.shape[-1]
    shuffled = torch.cat((values[..., ::2], values[..., 1::2].flip((-1,))), -1)
    phase = torch.arange(n, device=values.device, dtype=values.dtype) * (-torch.pi / (2 * n))
    return (torch.fft.fft(shuffled) * torch.polar(torch.ones_like(phase), phase)).real


def _idct(values: Tensor) -> Tensor:
    n = values.shape[-1]
    phase = torch.arange(n, device=values.device, dtype=values.dtype) * (torch.pi / (2 * n))
    imag = torch.cat((torch.zeros_like(values[..., :1]), -values[..., 1:].flip((-1,))), -1)
    shuffled = torch.fft.ifft(
        torch.complex(values, imag) * torch.polar(torch.ones_like(phase), phase)
    ).real
    result = torch.empty_like(values)
    result[..., ::2] = shuffled[..., :(n + 1) // 2]
    result[..., 1::2] = shuffled[..., (n + 1) // 2:].flip((-1,))
    return result


def screened_laplacian(field: Tensor, weight: float) -> Callable[[Tensor], Tensor]:
    """Build an approximate inverse Hessian for the pixel-unit field on this grid."""
    h, w = field.shape[-2:]
    span = max(h, w) - 1
    cy = torch.arange(h, device=field.device, dtype=field.dtype) * (torch.pi / (2 * h))
    cx = torch.arange(w, device=field.device, dtype=field.dtype) * (torch.pi / (2 * w))
    stiffness = 4 * max(weight, 0.01) / (span * span)
    eigenvalues = stiffness * (cy.sin().square()[:, None] + cx.sin().square())
    eigenvalues = eigenvalues + 0.05 / (h * w)

    def precondition(gradient: Tensor) -> Tensor:
        transformed = _dct(_dct(gradient).transpose(-1, -2)).transpose(-1, -2)
        transformed = transformed / eigenvalues
        return _idct(_idct(transformed).transpose(-1, -2)).transpose(-1, -2)

    return precondition


def reference_smoother(field: Tensor) -> Callable[[Tensor, Tensor], Tensor]:
    """Apply one multigrid heat-smoothing cycle with reflected endpoints."""
    h, w = field.shape[-2:]
    span = max(h, w) - 1
    if h != w or h & (h - 1):
        raise ValueError("Reference multigrid smoothing requires a dyadic square grid.")

    def neighbors(value: Tensor) -> Tensor:
        pad = F.pad(value, (1, 1, 1, 1), mode="reflect")
        return pad[..., :-2, 1:-1] + pad[..., 2:, 1:-1] + pad[..., 1:-1, :-2] + pad[..., 1:-1, 2:]

    def cycle(rhs: Tensor, sigma: Tensor) -> Tensor:
        width = rhs.shape[-1]
        if width == 1:
            return rhs
        tau = _batch_scalar(0.5 * (sigma * (width - 1)).square(), rhs)
        diagonal = 1 + 4 * tau
        solution = rhs / diagonal
        solution = (rhs + tau * neighbors(solution)) / diagonal
        residual = rhs - diagonal * solution + tau * neighbors(solution)
        coarse = cycle(F.avg_pool2d(residual, kernel_size=2), sigma)
        solution = solution + F.interpolate(coarse, scale_factor=2, mode="nearest")
        solution = (rhs + tau * neighbors(solution)) / diagonal
        return (rhs + tau * neighbors(solution)) / diagonal

    def smooth(gradient: Tensor, sigma: Tensor) -> Tensor:
        return cycle(gradient * span**2, sigma)

    return smooth


def minimize(
    initial: Tensor,
    objective: Callable[[Tensor], Loss],
    config: OptimizerConfig,
    *,
    precondition: Callable[[Tensor], Tensor] | None = None,
    value_grad: Callable[[Tensor], tuple[Loss, Tensor]] | None = None,
    reference_smoothing_sigma: float | None = None,
) -> tuple[Tensor, OptimizationHistory]:
    """Optimize each batch member with an independent step size and stopping test."""
    x = initial.detach()
    batch = x.shape[0]
    history = OptimizationHistory([], [], [], [], [], [], ["iteration_limit"] * batch)
    active = torch.ones(batch, device=x.device, dtype=torch.bool)
    previous_gradient = previous_preconditioned = direction = None
    previous_step = x.new_full((batch,), config.initial_step)
    precondition = precondition or (lambda gradient: gradient)
    use_reference = config.reference_schedule
    smooth_reference = reference_smoother(x) if use_reference else None
    filter_width = x.new_full((batch,), 1 if reference_smoothing_sigma is None else reference_smoothing_sigma)

    for iteration in range(config.iterations + 1):
        if value_grad is None:
            with torch.enable_grad():
                candidate = x.detach().requires_grad_()
                terms = objective(candidate)
                gradient, = torch.autograd.grad(
                    torch.where(terms.valid, terms.total, 0).sum(), candidate,
                )
        else:
            terms, gradient = value_grad(x)
        with torch.no_grad():
            norm = _dot(gradient, gradient).sqrt()
            finite = terms.total.isfinite() & norm.isfinite()
            if reference_smoothing_sigma is not None:
                converged = norm * (max(x.shape[-2:]) - 1) <= config.gradient_tolerance
            elif use_reference:
                converged = norm == 0
            else:
                converged = norm <= config.gradient_tolerance
            stopped = active & (~terms.valid | ~finite | converged)
            for index in stopped.nonzero().flatten().tolist():
                if not terms.valid[index]:
                    reason = "constant_image_or_insufficient_overlap"
                elif not finite[index]:
                    reason = "nonfinite_objective_or_gradient"
                else:
                    reason = "gradient_tolerance"
                history.stop_reason[index] = reason
            active = active & ~stopped
            record = torch.stack(
                (terms.total.detach(), terms.similarity.detach(),
                 terms.regularization.detach(), terms.overlap.detach(), norm),
            ).cpu().tolist()
            for series, values in zip(
                (history.objective, history.similarity, history.regularization,
                 history.overlap, history.gradient_norm), record, strict=True,
            ):
                series.append(values)
            if iteration == config.iterations or not active.any():
                break

            gradient = torch.where(_batch_scalar(active, x), gradient, 0)
            z = smooth_reference(gradient, filter_width) if use_reference else precondition(gradient)
            if previous_gradient is None:
                direction = -z
            else:
                if use_reference:
                    numerator = _dot(z, z)
                    denominator = _dot(previous_preconditioned, previous_preconditioned)
                    if iteration % 10 == 0:
                        numerator.zero_()
                else:
                    numerator = _dot(gradient, z - previous_preconditioned)
                    denominator = _dot(previous_gradient, previous_preconditioned)
                beta = (numerator / denominator.clamp_min(torch.finfo(x.dtype).tiny)).clamp_min(0)
                direction = -z + _batch_scalar(beta, x) * direction
                direction = torch.where(_batch_scalar(_dot(direction, gradient) < 0, x), direction, -z)

            def search(step: Tensor, direction: Tensor, pending: Tensor):
                accepted = torch.zeros_like(active)
                update = torch.zeros_like(x)
                best = terms.total.clone()
                accepted_steps = torch.zeros_like(step)
                slope = _dot(direction, gradient)
                grow = torch.zeros_like(active)
                for trial_index in range(config.line_search_trials):
                    delta = _batch_scalar(step, x) * direction
                    trial = objective(x + delta)
                    armijo = terms.total + (0.5 if use_reference else 1e-4) * step * slope
                    take = pending & trial.valid & trial.total.isfinite() & (trial.total < terms.total)
                    take = take & (trial.total <= armijo)
                    update = torch.where(_batch_scalar(take, x), delta, update)
                    best = torch.where(take, trial.total, best)
                    accepted_steps = torch.where(take, step, accepted_steps)
                    accepted = accepted | take
                    if use_reference:
                        if trial_index == 0:
                            grow = take
                        pending = pending & torch.where(grow, take, ~take) & (step > 2**-30) & (step <= 2**25)
                        step = torch.where(grow, step * 2, step / 2)
                    else:
                        pending = pending & ~take
                        step = torch.where(pending, step / 2, step)
                    if not pending.any():
                        break
                return accepted, update, accepted_steps, best

            proposed = previous_step if use_reference else (previous_step * 2).clamp_max(config.initial_step)
            accepted, delta, step, best = search(proposed, direction, active)
            retry = active & ~accepted
            if previous_gradient is not None and retry.any():
                fallback = -z
                restarted, fallback_delta, fallback_step, fallback_best = search(
                    proposed if use_reference else x.new_full((batch,), config.initial_step), fallback, retry,
                )
                delta = torch.where(_batch_scalar(restarted, x), fallback_delta, delta)
                step = torch.where(restarted, fallback_step, step)
                direction = torch.where(_batch_scalar(restarted, x), fallback, direction)
                best = torch.where(restarted, fallback_best, best)
                accepted = accepted | restarted

            if use_reference and reference_smoothing_sigma is None:
                gain = terms.total - best
                refine = active & (gain < 1e-5) & (filter_width / 2 > 1e-4)
                done = active & ~refine & (gain <= config.gradient_tolerance)
                for index in done.nonzero().flatten().tolist():
                    history.stop_reason[index] = "energy_tolerance" if accepted[index] else "line_search_stalled"
                active = active & ~done
                filter_width = torch.where(refine, filter_width / 2, filter_width)
                step = torch.where(refine, config.initial_step, step)
                direction = torch.where(_batch_scalar(refine, x), 0, direction)
            else:
                for index in (active & ~accepted).nonzero().flatten().tolist():
                    history.stop_reason[index] = "line_search_stalled"
                active = active & accepted
            history.step.append(torch.where(accepted, step, 0).cpu().tolist())
            if not active.any():
                break
            x = x + delta
            previous_gradient, previous_preconditioned = gradient, z
            previous_step = step

    return x.detach(), history
