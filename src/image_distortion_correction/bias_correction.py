"""Estimate the single common pull map that makes the individual maps small."""

from dataclasses import replace
from math import sqrt

import torch
from torch import Tensor

from .deformation import pull
from .losses import GaussGrid, Loss
from .optimization import OptimizationHistory, OptimizerConfig, minimize


def reduce_bias(
    fields: Tensor,
    *,
    batch_size: int,
    optimizer: OptimizerConfig,
    min_overlap: float = 0.5,
    ncc: str = "overlap",
    quadrature: bool = False,
) -> tuple[Tensor, OptimizationHistory]:
    """Minimize the masked squared norm of shared(x) + fields(x + shared(x)).

    Gradients are accumulated per chunk so only one warp's graph is retained.
    The denominator is fixed to the full stack size. The overlap guard prevents
    solutions that move most of the common image outside the field of view.
    """
    h, w = fields.shape[-2:]
    pixels = fields.shape[0] * h * w
    initial = fields.new_zeros((1, 2, h, w))
    gauss = GaussGrid.from_field(initial) if quadrature else None
    span = max(h, w) - 1

    def chunk_loss(chunk: Tensor, shared: Tensor) -> tuple[Tensor, Tensor]:
        if gauss is None:
            sampled, valid = pull(chunk, shared, padding="border")
            residual = shared + sampled
        else:
            offset = gauss.sample(shared).permute(0, 2, 3, 1)
            points = gauss.pixels + offset
            within = (points >= 0) & (points <= gauss.limits)
            offset = torch.where(within, offset, offset.detach())
            sampled = gauss.sample(chunk, gauss.pixels + offset)
            residual = offset.permute(0, 3, 1, 2) + sampled
            valid = within.all(dim=-1).unsqueeze(1).expand(len(chunk), -1, -1, -1)
        squared = residual.square().sum(dim=1, keepdim=True)
        if ncc == "overlap":
            squared = torch.where(valid, squared, 0)
        scale = 1 / pixels if gauss is None else gauss.weights / span**2
        return (squared.flatten(1).sum(dim=1) / 2) * scale, valid.flatten(1).sum(dim=1)

    def evaluate(shared: Tensor, differentiate: bool = False):
        energy = shared.new_zeros(1)
        covered = torch.zeros(1, device=shared.device, dtype=torch.int64)
        gradient = torch.zeros_like(shared)
        for chunk in fields.split(batch_size):
            if differentiate:
                with torch.enable_grad():
                    trial = shared.expand(len(chunk), -1, -1, -1).clone().detach().requires_grad_()
                    part, count = chunk_loss(chunk, trial)
                    derivative, = torch.autograd.grad(part.sum(), trial)
                for frame_gradient in derivative.detach():
                    gradient += frame_gradient
            else:
                part, count = chunk_loss(chunk, shared)
            for frame_energy in part.detach():
                energy += frame_energy
            covered += count.sum()

        sample_count = pixels if gauss is None else fields.shape[0] * gauss.pixels[..., 0].numel()
        overlap = covered.to(shared.dtype) / sample_count
        terms = Loss(energy, energy, torch.zeros_like(energy), overlap, overlap >= min_overlap)
        return terms, gradient

    match_schedule = quadrature and optimizer.reference_schedule
    step_scale = h * w if gauss is None else h * w * span**2 / fields.shape[0]
    return minimize(
        initial, lambda shared: evaluate(shared)[0], replace(optimizer, reference_schedule=match_schedule),
        precondition=lambda gradient: gradient * step_scale,
        value_grad=lambda shared: evaluate(shared, differentiate=True),
        reference_smoothing_sigma=sqrt(10 / span) if match_schedule else None,
    )
