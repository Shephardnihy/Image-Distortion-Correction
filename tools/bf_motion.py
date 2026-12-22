"""Measure bright-field texture motion in the local EuAl4 scan, without phase retrieval."""

from pathlib import Path

import numpy as np
from scipy import fft, ndimage

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Neural STEM Simulation" / "data" / "12"
OUT = ROOT / "data" / "bf_test"
STEP = 0.499  # angstroms


def raw_disc(path=DATA / "STEM SI.dm4"):
    # Dataset-specific little-endian int32 DM4 array tag. Verify before mapping.
    path = Path(path)
    offset = 2609550
    tag = b"%%%%" + np.asarray([3, 20, 5, 10000 * 128**2], dtype=">u8").tobytes()
    with path.open("rb") as f:
        f.seek(offset - len(tag))
        if f.read(len(tag)) != tag:
            raise ValueError("Expected the original dataset 12 DM4 array tag")
    raw = np.memmap(path, dtype="<i4", mode="r", offset=offset, shape=(10000, 128, 128))
    return raw[:, 28:100, 28:100][:, ::-1]


def frames(exclude=None, *, path=DATA / "STEM SI.dm4"):
    a = raw_disc(path).astype(np.float32)
    if exclude is not None:
        # Constant pixels become unity after normalization, before any smoothing.
        a[:, exclude] = 1
    a /= np.maximum(a.mean(0), 1)
    return ndimage.gaussian_filter(a, (0, 1.25, 1.25))


def register(a):
    """Symmetric normalized correlation restricted to the disc interior."""
    y, x = np.mgrid[-36:36, -36:36] + 0.5
    w = np.clip((26 - np.hypot(y, x)) / 5, 0, 1).astype("f")
    w /= w.sum()
    fw = fft.rfft2(w).conj()
    sl = np.arange(-6, 7)

    def corr(u, v):
        z = fft.irfft2(u * v)
        return z[:, sl[:, None], sl]

    def scores(ids):
        z = a[ids]
        f = fft.rfft2(z)
        var = corr(fw, fft.rfft2(z**2)) - corr(fw, f) ** 2
        centered = (z - (z * w).sum((1, 2), keepdims=True)) * w
        return fft.rfft2(centered).conj(), f, np.sqrt(np.maximum(var, 1e-10))

    def one(u, v):
        return corr(u[0], v[1]) / (u[2][:, 6, 6, None, None] * v[2])

    grid = np.arange(len(a)).reshape(100, 100)
    for axis in (1, 0):
        src = np.take(grid, np.arange(99), axis=axis)
        batches = []
        for ii in np.array_split(src.ravel(), 40):
            u, v = scores(ii), scores(ii + (1 if axis else 100))
            score = (one(u, v) + one(v, u)[:, ::-1, ::-1]) / 2
            batches.append(score)
        s = np.concatenate(batches).reshape(*src.shape, 13, 13)
        yield s


def peak(s):
    """Fit a paraboloid near the strongest peak, including the mixed term."""
    a = s.reshape(-1, 13, 13)
    i = np.arange(len(a))
    y, x = np.unravel_index(a.reshape(len(a), -1).argmax(1), (13, 13))
    edge = (y == 0) | (x == 0) | (y == 12) | (x == 12)
    y, x = y.clip(1, 11), x.clip(1, 11)
    c = a[i, y, x]
    dy = (a[i, y + 1, x] - a[i, y - 1, x]) / 2
    dx = (a[i, y, x + 1] - a[i, y, x - 1]) / 2
    yy = 2 * c - a[i, y + 1, x] - a[i, y - 1, x]
    xx = 2 * c - a[i, y, x + 1] - a[i, y, x - 1]
    yx = (
        a[i, y + 1, x - 1]
        + a[i, y - 1, x + 1]
        - a[i, y + 1, x + 1]
        - a[i, y - 1, x - 1]
    ) / 4
    det = yy * xx - yx * yx
    edge |= (det <= 0) | (yy <= 0)
    det = np.maximum(det, 1e-12)
    off = np.column_stack([xx * dy - yx * dx, yy * dx - yx * dy]) / det[:, None]
    motion = np.column_stack([y, x]) - 6 + off
    motion[edge | (np.abs(off).max(1) > 1)] = np.nan
    return motion.reshape(*s.shape[:-2], 2)


def solve(du, dv, weight):
    """Solve min ||grad e - (du,dv)||² + weight ||e||² with free boundaries."""
    rhs = np.zeros((100, 100, 2))
    rhs[:, :-1] -= du
    rhs[:, 1:] += du
    rhs[:-1] -= dv
    rhs[1:] += dv
    k = 2 - 2 * np.cos(np.arange(100) * np.pi / 100)
    eigenvalues = k[:, None] + k[None, :] + weight
    eigenvalues[0, 0] = 1
    b = fft.dctn(rhs, axes=(0, 1), norm="ortho")
    b[0, 0] = 0
    return fft.idctn(b / eigenvalues[:, :, None], axes=(0, 1), norm="ortho")


def motion(fast, slow):
    u, v = peak(fast), peak(slow)
    basis = np.array([np.nanmean(m, (0, 1)) for m in (u, v)])
    transform = np.linalg.inv(basis) * STEP
    du, dv = u @ transform - [STEP, 0], v @ transform - [0, STEP]
    assert np.isfinite(du).all()
    # Fill the few rejected vertical edges using the same row transition.
    filled = np.where(np.isnan(dv), np.nanmean(dv, 1, keepdims=True), dv)
    err = solve(du, filled, 0.1)
    return err, du, dv, filled, basis


def estimate(fast, slow):
    err, du, dv, filled, basis = motion(fast, slow)
    grid = np.indices((100, 100))[::-1].transpose(1, 2, 0) * STEP
    np.savez(
        OUT / "estimate.npz",
        grid=grid,
        correction=err,
        du=du,
        dv=dv,
        unregularized=solve(du, filled, 0),
        basis=basis,
    )
    ij = np.indices((100, 100)).transpose(1, 2, 0)
    np.savetxt(
        OUT / "positions.csv",
        np.concatenate([ij, grid, err, grid + err], axis=2).reshape(-1, 8),
        delimiter=",",
        fmt=["%d", "%d"] + ["%.7f"] * 6,
        header="row,col,nominal_x_A,nominal_y_A,dx_A,dy_A,x_A,y_A",
        comments="",
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    fast, slow = register(frames())
    np.savez(OUT / "scores.npz", fast=fast, slow=slow)
    estimate(fast, slow)
