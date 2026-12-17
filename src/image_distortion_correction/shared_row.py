"""Shared orthogonal temporal bases for horizontal raster displacement."""
import math

import torch
from torch import nn


class SineBasis(nn.Module):
    def __init__(self, depth, width, rank, omega):
        super().__init__()
        if depth < 1 or rank > width:
            raise ValueError("Require depth >= 1 and rank <= width")
        self.layers = nn.ModuleList(
            nn.Linear(width if i else 1, width) for i in range(depth)
        )
        self.head = nn.Linear(width, rank, bias=False)
        self.omega = omega

    def forward(self, t):
        for i, layer in enumerate(self.layers):
            t = torch.sin(layer(t) * (3 if i else self.omega))
        return self.head(t)


class SharedRowINR(nn.Module):
    """Positive dx samples input at x+dx. All shifts are relative to the stack."""
    def __init__(self, frames, rows, depths=(2, 4), ranks=(12, 16),
                 width=64, split=16, ceiling=160):
        super().__init__()
        if not (0 < split < ceiling < rows and 0 < ranks[0] <= split
                and 0 < ranks[1] <= ceiling - split):
            raise ValueError("Invalid cosine bands or basis ranks")
        t = (torch.arange(rows, dtype=torch.float64)[:, None] + .5) / rows
        modes = torch.cos(math.pi * t * torch.arange(1, ceiling + 1)) * math.sqrt(2 / rows)
        self.register_buffer("time", (2 * t - 1).float())
        self.register_buffer("low", modes[:, :split].float())
        self.register_buffer("high", modes[:, split:].float())
        self.slow = SineBasis(depths[0], width, ranks[0], math.pi * split / 2)
        self.fast = SineBasis(depths[1], width, ranks[1], math.pi * ceiling / 2)
        self.rigid = nn.Parameter(torch.zeros(frames, 1))
        self.weights = nn.ParameterList(
            nn.Parameter(torch.zeros(frames, k)) for k in ranks
        )

    def bases(self):
        # QR in disjoint cosine subspaces. Fix signs to avoid arbitrary flips.
        result = []
        for net, band in ((self.slow, self.low), (self.fast, self.high)):
            q, r = torch.linalg.qr(band.T @ net(self.time))
            result.append((band @ q) * r.diagonal().sign() * math.sqrt(len(self.time)))
        return result

    def forward(self):
        parts = [self.rigid] + [w @ b.T for w, b in zip(self.weights, self.bases())]
        return tuple(p - p.mean(0) for p in parts)
