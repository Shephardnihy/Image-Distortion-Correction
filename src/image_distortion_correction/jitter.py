"""Sparse frame-specific XY jitter for the observed-to-specimen row map."""
import math

import torch
from torch import nn

from .joint_specimen import JointSpecimen
from .shared_row import SharedRowINR


def db4_details(rows, levels=4):
    """Orthonormal db4 details with complete support inside the scan."""
    if levels < 1 or rows < 7 * (2**levels - 1) + 1:
        raise ValueError("Not enough rows for the requested db4 detail levels")
    low = torch.tensor([.2303778133088965, .7148465705529157, .6308807679298589,
                        -.02798376941685985, -.1870348117190931, .03084138183556076,
                        .0328830116668852, -.01059740178506903], dtype=torch.float64)
    high = low.flip(0) * low.new_tensor([1, -1] * 4)
    scaling = torch.eye(rows, dtype=low.dtype)
    blocks = []
    for _ in range(levels):
        windows = scaling.unfold(0, 8, 2)
        blocks.append(windows @ high)
        scaling = windows @ low
    return torch.cat(blocks), tuple(map(len, blocks))


class WaveletJitter(nn.Module):
    """Independent group-sparse XY coefficients, centered after synthesis."""

    def __init__(self, frames, rows, levels=4):
        super().__init__()
        basis, self.counts = db4_details(rows, levels)
        self.register_buffer("basis", basis.float(), persistent=False)
        self.coeff = nn.Parameter(torch.zeros(2, frames, len(basis)))

    def forward(self):
        field = self.coeff @ self.basis
        return field - field.mean(dim=1, keepdim=True)

    def restart(self):
        """Start a new dual-averaging stage at the current coefficients."""
        self._dual = self.coeff.detach().clone()
        self._threshold = 0.

    @torch.no_grad()
    def step(self, rate, penalty):
        """Regularized dual averaging for a loss averaged over frames and rows."""
        if not (math.isfinite(rate) and rate > 0 and math.isfinite(penalty) and penalty >= 0):
            raise ValueError("Invalid step size or group penalty")
        if not hasattr(self, "_dual"):
            self.restart()
        p = self.coeff
        self._dual.add_(p.grad, alpha=-rate * p.shape[1] * self.basis.shape[1])
        self._threshold += rate * penalty
        norm = torch.linalg.vector_norm(self._dual, dim=0)
        p.copy_(self._dual * (1 - self._threshold / norm.clamp_min(1e-12)).relu())
        p.grad = None


class JitterSpecimen(nn.Module):
    """Expanded joint INR with a shared column profile and additive row jitter."""

    def __init__(self, frames, rows, width, levels=4):
        super().__init__()
        self.net = JointSpecimen(frames, rows)
        self.net.motion = SharedRowINR(2*frames, rows, ranks=(15, 32), ceiling=160)
        self.jitter = WaveletJitter(frames, rows, levels)
        axis = (torch.arange(width) + .5) / width
        self.register_buffer("modes", torch.cos(torch.pi * axis[:, None] * torch.arange(1, 19)))
        self.shape = nn.Parameter(torch.randn(18) * .03)
        self.amplitude = nn.Parameter(torch.zeros(frames))

    def profile(self):
        return (self.amplitude - self.amplitude.mean())[:, None] * (self.modes @ self.shape)

    def fields(self):
        return sum(self.net.components()) + self.jitter(), self.profile()

    def forward(self, f, r, c):
        field, profile = self.fields()
        xy = torch.stack((c + field[0, f, r] + profile[f, c], r + field[1, f, r]), 1)
        return self.net.specimen(xy), field, profile


