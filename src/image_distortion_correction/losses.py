"""Negative normalized cross-correlation and finite-element Dirichlet energy."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import grid_sample

from .deformation import pull


@dataclass
class Loss:
    total: Tensor
    similarity: Tensor
    regularization: Tensor
    overlap: Tensor
    valid: Tensor


def dirichlet(field: Tensor) -> Tensor:
    """Exact integral of squared gradient for the bilinear field on rectangular cells."""
    span = max(field.shape[-2:]) - 1
    ux = torch.diff(field, dim=-1) / span
    uy = torch.diff(field, dim=-2) / span
    # Grid spacing is the same along x and y in this domain. It cancels
    # between the derivative squared and cell area. The remaining 1/3
    # comes from integrating the square of each linear transverse profile.
    top, bottom = ux[..., :-1, :], ux[..., 1:, :]
    left, right = uy[..., :, :-1], uy[..., :, 1:]
    x_energy = top.square() + top * bottom + bottom.square()
    y_energy = left.square() + left * right + right.square()
    return (x_energy + y_energy).sum(dim=(1, 2, 3)) / 3


def _mass_x(values: Tensor) -> Tensor:
    left = values[..., :-1]
    right = values[..., 1:]
    zero = torch.zeros_like(values[..., :1])
    return (
        torch.cat((left / 3 + right / 6, zero), dim=-1)
        + torch.cat((zero, left / 6 + right / 3), dim=-1)
    )


def _mass(values: Tensor) -> Tensor:
    height, width = values.shape[-2:]
    return _mass_x(_mass_x(values).transpose(-1, -2)).transpose(-1, -2) / (
        max(height - 1, width - 1) ** 2
    )


@dataclass
class GaussGrid:
    """Tensor-product third-order Gauss quadrature for bilinear fields."""

    pixels: Tensor
    scale: Tensor
    weights: Tensor
    limits: Tensor

    @classmethod
    def from_field(cls, field: Tensor) -> "GaussGrid":
        h, w = field.shape[-2:]
        points = field.new_tensor([0.2113248654051871, 0.7886751345948129])
        x = (torch.arange(w - 1, device=field.device, dtype=field.dtype)[:, None] + points).flatten()
        y = (torch.arange(h - 1, device=field.device, dtype=field.dtype)[:, None] + points).flatten()
        qy, qx = torch.meshgrid(y, x, indexing="ij")
        pixels = torch.stack((qx, qy), dim=-1).unsqueeze(0)
        qweights = field.new_tensor(0.25 / (max(h, w) - 1) ** 2)
        limits = field.new_tensor([w - 1, h - 1])
        return cls(pixels, 2 / limits, qweights, limits)

    def sample(self, values: Tensor, points: Tensor | None = None) -> Tensor:
        if points is None:
            points = self.pixels
        grid = (points * self.scale - 1).expand(values.shape[0], -1, -1, -1)
        return grid_sample(values, grid, padding_mode="border", align_corners=True)


def weak_ncc_value_grad(
    target: Tensor,
    frames: Tensor,
    field: Tensor,
    weight: float,
    *,
    quadrature: GaussGrid,
    min_overlap: float,
) -> tuple[Loss, Tensor]:
    """Differentiate the C++ weak-form NCC force using a frozen nodal normalization."""
    with torch.no_grad():
        terms = registration_loss(target, frames, field, weight, min_overlap=min_overlap, ncc="quocmesh")
        warped, _ = pull(frames, field, padding="border")
        dims = (1, 2, 3)
        a = target - _mass(target).sum(dim=dims, keepdim=True)
        b = warped - _mass(warped).sum(dim=dims, keepdim=True)
        eps = torch.finfo(field.dtype).tiny
        a_norm = (a * _mass(a)).sum(dim=dims, keepdim=True).clamp_min(eps).sqrt()
        b_norm = (b * _mass(b)).sum(dim=dims, keepdim=True).clamp_min(eps).sqrt()
        coefficient = (a / a_norm + terms.similarity[:, None, None, None] * b / b_norm) / b_norm
        coefficient = torch.where(terms.valid[:, None, None, None], coefficient, 0)
        weighted = quadrature.sample(coefficient) * quadrature.weights
    with torch.enable_grad():
        current = field.detach().requires_grad_()
        displaced = quadrature.pixels + quadrature.sample(current).permute(0, 2, 3, 1)
        inside = ((displaced >= 0) & (displaced <= quadrature.limits)).all(dim=-1)
        deformed = quadrature.sample(frames, displaced)
        similarity = -torch.where(inside[:, None], deformed * weighted, 0).sum()
        energy = similarity + (weight / 2) * dirichlet(current).sum()
        derivative, = torch.autograd.grad(energy, current)
    return terms, derivative.detach()


def registration_loss(
    target: Tensor,
    frames: Tensor,
    field: Tensor,
    weight: float,
    *,
    min_overlap: float = 0.5,
    ncc: str = "overlap",
) -> Loss:
    """Compute terms per independently registered frame pair."""
    dims = (1, 2, 3)
    warped, valid_pixels = pull(frames, field, padding="border")
    overlap = valid_pixels.float().mean(dim=dims)
    if ncc == "overlap":
        mask = valid_pixels.to(field.dtype)
        count = mask.sum(dim=dims, keepdim=True).clamp_min(1)
        a = mask * (target - (target * mask).sum(dim=dims, keepdim=True) / count)
        b = mask * (warped - (warped * mask).sum(dim=dims, keepdim=True) / count)
        product_a, product_b = a, b
    elif ncc == "quocmesh":
        # The C++ default uses clamped image values and the full Q1 mass
        # matrix for means, variances and covariance.
        a = target - _mass(target).sum(dim=dims, keepdim=True)
        b = warped - _mass(warped).sum(dim=dims, keepdim=True)
        product_a, product_b = _mass(a), _mass(b)
    else:
        raise ValueError(f"Unsupported NCC {ncc!r}.")
    norm_a = (a * product_a).sum(dim=dims)
    norm_b = (b * product_b).sum(dim=dims)
    eps = torch.finfo(field.dtype).tiny
    similarity = -(a * product_b).sum(dim=dims) / (
        norm_a.clamp_min(eps).sqrt() * norm_b.clamp_min(eps).sqrt()
    )
    regularization = (weight / 2) * dirichlet(field)
    valid = (overlap >= min_overlap) & (norm_a > eps) & (norm_b > eps)
    total = similarity + regularization
    return Loss(total, similarity, regularization, overlap, valid)
