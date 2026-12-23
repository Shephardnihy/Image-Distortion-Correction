"""Progressively refined separable motion fitted jointly with a continuous specimen."""
import math

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from torch import nn
from torch.nn import functional as F

from .joint_specimen import JointSpecimen
from .specimen_fit import seed_specimen


def resize(factor, length):
    if factor.shape[-2] == length:
        return factor
    n, _, _, k = factor.shape
    t = factor.reshape(2*n, -1, k).transpose(1, 2)
    return F.interpolate(t, size=length, mode="linear", align_corners=True).transpose(1, 2).reshape(n, 2, length, k)


class SeparableMotion(nn.Module):
    """XY fields Y @ X.T with the common frame mean removed at each pixel."""

    def __init__(self, n, h, w, rank, device, previous=None):
        super().__init__()
        self.y = nn.Parameter(torch.zeros(n, 2, h, rank, device=device))
        self.x = nn.Parameter(torch.zeros(n, 2, w, rank, device=device))
        with torch.no_grad():
            old = 0
            if previous is not None:
                old = previous.y.shape[-1]
                self.y[..., :old].copy_(resize(previous.y, h))
                self.x[..., :old].copy_(resize(previous.x, w))
            # One nonzero factor per new term gives zero displacement and nonzero gradients.
            for j in range(old, rank):
                factor = self.x if j % 2 == 0 else self.y
                factor[..., j].normal_(1. if j < 2 else 0., .005)

    @staticmethod
    def center(field):
        return field - field.mean(0, keepdim=True)

    def forward(self, r, c, h, w):
        # The same sites in every frame allow exact centering without a dense grid.
        y = resize(self.y, h).index_select(2, r)
        x = resize(self.x, w).index_select(2, c)
        return self.center((y*x).sum(-1))

    def dense(self, h, w):
        return self.center(resize(self.y, h) @ resize(self.x, w).transpose(-1, -2))


def check_cells(d):
    """A bilinear map has an affine determinant in each cell. Check all four corners."""
    x, y = d.diff(dim=-1), d.diff(dim=-2)
    for a in (x[:, :, :-1], x[:, :, 1:]):
        for b in (y[:, :, :, :-1], y[:, :, :, 1:]):
            det = (1+a[:, 0])*(1+b[:, 1]) - a[:, 1]*b[:, 0]
            if not (det > 0).all():
                raise ValueError("Folded low-rank map. Reduce rank or use a shorter training schedule.")


@torch.no_grad()
def invert(d):
    """Invert p + D(p) = q in batches with border extension and residual checks."""
    _, _, h, w = d.shape
    rows, cols = torch.meshgrid(torch.arange(h, device=d.device), torch.arange(w, device=d.device),
                                indexing="ij")
    grid = torch.stack((cols, rows), -1)
    scale = d.new_tensor([2/(w-1), 2/(h-1)])
    offsets = []
    for part in d.split(4):
        check_cells(part)
        u = -part
        for i in range(60):
            coord = (grid + u.movedim(1, -1))*scale - 1
            residual = u + F.grid_sample(part, coord, padding_mode="border", align_corners=True)
            if i % 5 == 4 and residual.abs().amax() < 5e-4:
                break
            u = u - residual*(1. if i < 10 else .6)
        else:
            raise ValueError("Low-rank map inversion did not reach 0.0005 px accuracy.")
        offsets.append(u.cpu().numpy())
    return np.concatenate(offsets)


def schedule(steps, rank):
    """Fractional boundaries preserve the stage order for shortened fits."""
    ends = [steps*t//1500 for t in (100, 300, 600, 1000, 1500)]
    for start, end, stride, k, lr in zip(
            [0]+ends[:-1], ends, (16, 16, 4, 1, 1),
            (4, 4, 8, 16, rank), (0., .025, .011, .002, .0007)):
        if end > start:
            yield start, end, stride, min(rank, k), lr


def fit_lowrank(a, device, preset, steps, rank):
    n, h, w = a.shape
    if type(rank) is not int or not 1 <= rank <= min(h, w):
        raise ValueError("rank must be a positive integer no larger than the smaller image dimension.")
    morph = preset == "CsV3Sb5"
    center, scale = {"EuAl4": (31000, 2500), "CsV3Sb5": (24000, 8000),
                     "auto": (a.mean(), a.std())}[preset]
    torch.manual_seed(42)
    net = JointSpecimen(n, h)
    del net.motion
    net = net.to(device)
    seed_specimen(net, a, np.arange(w), center, morph)
    data = torch.as_tensor((a-center)/scale, device=device)
    opt = torch.optim.Adam([
        dict(params=net.first.parameters(), lr=.025),
        dict(params=[*net.hidden.parameters(), *net.output.parameters()], lr=.001)])
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    sites = max(1, 32768//n)
    history = []
    motion = None
    for start, end, stride, k, lr in schedule(steps, rank):
        motion = SeparableMotion(n, math.ceil(h/stride), math.ceil(w/stride), k, device, motion)
        mover = torch.optim.Adam(motion.parameters(), lr=lr*(2 if morph else 1))
        anneal = torch.optim.lr_scheduler.CosineAnnealingLR(mover, end-start, eta_min=.0001)
        motion.requires_grad_(bool(lr))
        for _ in range(start, end):
            r = torch.randint(h, (sites,), device=device)
            c = torch.randint(w, (sites,), device=device)
            # Forward differences, using the last interior cell at the boundary.
            rr, cc = r.clamp_max(h-2), c.clamp_max(w-2)
            shifts = motion(torch.cat((r, rr, rr+1, rr)), torch.cat((c, cc, cc, cc+1)), h, w)
            d, origin, below, right = shifts.chunk(4, dim=-1)
            dx, dy = right-origin, below-origin
            det = (1+dx[:, 0])*(1+dy[:, 1]) - dx[:, 1]*dy[:, 0]
            grad = (dx.square()+dy.square()+1e-4).sqrt().mean() - .01
            jac = torch.relu(.65-det).square().mean()
            strain = torch.relu(dx.abs()-.3).square().mean() + torch.relu(dy.abs()-.3).square().mean()
            mag = d.square().mean()
            power = sum(t.square().mean((0,1,2)) for t in motion.parameters())
            factors = .025*power[:2].sum() + power[2:].sum()
            xy = torch.stack((c, r)) + d
            pred = net.specimen(xy.transpose(1, 2).reshape(-1, 2)).view(n, sites)
            mse = (pred-data[:, r, c]).square().mean()
            loss = mse + (.001 if morph else .003)*grad + 3*jac + 2*strain
            loss = loss + (.00008 if morph else .003)*factors + (.000003 if morph else .0005)*mag
            opt.zero_grad(set_to_none=True)
            mover.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            decay.step()
            if lr:
                mover.step()
                anneal.step()
            history.append(torch.stack((loss, mse, grad, jac, mag, strain, factors)).detach())
    with torch.no_grad():
        fields = invert(motion.dense(h, w))
    y, x = np.indices((h, w))
    corrected = np.empty_like(a)
    for i, (dx, dy) in enumerate(fields):
        corrected[i] = map_coordinates(a[i], [y+dy, x+dx], order=1)
    keys = ("Specimen loss", "Data MSE", "Gradient", "Jacobian penalty", "Motion power", "Strain penalty", "Factor power")
    return corrected, fields, dict(zip(keys, torch.stack(history).cpu().numpy().T))
