"""Compare detector-plane optical flow for neighboring EuAl4 diffraction frames."""

import csv

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from bf_motion import DATA, OUT, ROOT, STEP, frames, peak, register, solve
from bf_validation import detector_images, lattice_modes, predict, spectrum
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree


def update(moment):
    xx, xy, yy, xt, yt = moment.unbind(1)
    # Damping relative to the local gradient energy.
    reg = 0.015 * (xx + yy) + 1.0e-6
    xx, yy = xx + reg, yy + reg
    det = xx * yy - xy.square()
    return torch.stack(((yy * xt - xy * yt) / det, (xx * yt - xy * xt) / det), -1)


def lk(a, b, grid, mask, start=None, dense=False, robust=False, n=6):
    """Symmetric Lucas-Kanade updates with bilinear midpoint warps, detector x,y."""
    v = a.new_zeros((len(a), 1, 1, 2)) if start is None else start[:, None, None, :]
    for _ in range(n):
        p = F.grid_sample(a, (grid - v * 0.5) / 36, align_corners=False)
        q = F.grid_sample(b, (grid + v * 0.5) / 36, align_corners=False)
        dt = p[:, 0] - q[:, 0]
        x, y = ((p[:, 1:] + q[:, 1:]) * 0.5).unbind(1)
        moments = torch.stack((x * x, x * y, y * y, x * dt, y * dt), 1) * mask
        if robust:
            moments = moments * torch.rsqrt(1 + (dt[:, None] / 0.22) ** 2)
        if dense:
            avg = F.avg_pool2d(moments, 13, stride=1, padding=6)
        else:
            avg = moments.mean((2, 3), keepdim=True)
        v = (v + 0.8 * update(avg).clamp(-2, 2)).clamp(-6, 6)
    if dense:
        return (v * mask[..., None]).sum((1, 2)) / mask.sum()
    return v[:, 0, 0]


@torch.no_grad()
def flow(a, ncc=None):
    """Yield fast and slow global LK shifts. Supplying NCC seeds adds benchmark variants."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a = torch.from_numpy(a).to(dev)
    y, x = torch.gradient(a, dim=(1, 2))
    frames3 = torch.stack([a, x, y], 1)
    del a, x, y
    t = torch.arange(-26, 26, device=dev) + 0.5
    grid = torch.stack(torch.meshgrid(t, t, indexing="xy"), -1)
    mask = ((26 - grid.norm(dim=-1)) / 5).clamp(0, 1)
    ids = np.arange(10000).reshape(100, 100)
    for axis, seeds in zip([1, 0], (None, None) if ncc is None else ncc):
        src = np.take(ids, np.arange(99), axis=axis)
        offset = 1 if axis else 100
        if seeds is not None:
            seeds = np.where(np.isnan(seeds), np.nanmean(seeds, 1, keepdims=True), seeds)
            starts = torch.tensor(seeds.reshape(-1, 2), device=dev, dtype=torch.float32)
        batches = []
        for i in range(0, src.size, 512):
            index = torch.tensor(src.ravel()[i : i + 512], device=dev)
            args = frames3[index], frames3[index + offset], grid, mask
            batch = [lk(*args)]
            if seeds is not None:
                batch.append(lk(*args, dense=True))
                batch.append(lk(*args, start=starts[i : i + 512], robust=True, n=3))
            batches.append(torch.stack(batch))
        shifts = torch.cat(batches, dim=1).cpu().numpy().reshape(-1, *src.shape, 2)
        yield shifts[0] if seeds is None else shifts


def coords(u, v):
    # Keep the calibration in float64 even when LK runs alone in float32.
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    basis = np.array([np.nanmean(m, (0, 1)) for m in (u, v)])
    inv = np.linalg.inv(basis) * STEP
    du, dv = u @ inv - [STEP, 0], v @ inv - [0, STEP]
    filled = np.where(np.isnan(dv), np.nanmean(dv, 1, keepdims=True), dv)
    return solve(du, filled, 0.1), du, dv


def references(grid):
    refs = []
    for path in sorted(DATA.glob("*/*/model_iter0200.hdf5")):
        with h5py.File(path) as h:
            xy = (
                h["model_attributes/crop_pos"][:]
                + h["optimizable_tensors/probe_pos_shifts"][:]
            )
            xy = xy.reshape(100, 100, 2) * h["model_attributes/dx"][()]
        basis = np.array([np.diff(xy, axis=i).mean((0, 1)) for i in (1, 0)])
        ref = xy @ np.linalg.inv(basis) * STEP - grid * STEP
        refs.append(ref - ref.mean((0, 1)))
    return np.stack(refs)


def rms(x):
    return np.sqrt(np.nanmean(x**2)) * 100


def channels(a):
    # Virtual detector channels sampled on a 4-pixel grid.
    y, x = np.mgrid[-34:36:4, -34:36:4]
    inside = (x * x + y * y) < 26**2
    return np.ascontiguousarray(a[:, y[inside] + 36, x[inside] + 36] - 1)


def refine(values, grid, e, n=2, sigma=1.5, ridge=0.03, reg=0.2):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    z = torch.as_tensor(values, device=device)
    init = torch.tensor((e / STEP).reshape(-1, 2), device=device, dtype=z.dtype)
    pos = torch.tensor(grid.reshape(-1, 2), device=device, dtype=z.dtype)
    # Fixed neighborhood in the nominal scan. Omit target from its own predictor.
    neighbors = cKDTree(grid.reshape(-1, 2)).query(grid.reshape(-1, 2), k=25)[1][:, 1:]
    ids = torch.as_tensor(neighbors, device=device)
    samples = z[ids]
    eye = torch.eye(24, device=device)
    e0 = init
    for _ in range(n):
        xy = pos + e0
        delta = xy[ids] - xy[:, None, :]
        r2 = delta.square().sum(-1, keepdim=True)
        pair = r2 + r2.transpose(1, 2) - 2 * delta @ delta.transpose(1, 2)
        gram = torch.exp(pair * (-0.5 / sigma**2)) + eye * ridge
        k = torch.exp(r2 * (-0.5 / sigma**2))
        design = torch.cat([k, k * delta / sigma**2], -1)
        coeff = torch.linalg.solve(gram, design)
        pred, gx, gy = (coeff.transpose(1, 2) @ samples).unbind(1)
        residual = z - pred
        moments = torch.stack(
            (gx * gx, gx * gy, gy * gy, gx * residual, gy * residual), 1
        ).mean(2)
        step = update(moments)
        e0 = e0 + 0.55 * (step.clamp(-0.4, 0.4) + reg * (init - e0))
        yield e0.cpu().numpy().reshape(100, 100, 2) * STEP


NAMES = [
    "Correlation",
    "Global LK",
    "Dense LK",
    "Correlation + robust LK",
    "Multi-channel alone",
    "Correlation + multi-channel",
]


def measure():
    _, center = detector_images()
    for key, mask in [("full", None), ("held", center)]:
        a = frames(exclude=mask)
        ncc = [peak(s)[..., ::-1] for s in register(a)]
        u, v = flow(a, ncc)
        np.savez(
            OUT / f"flow_{key}.npz",
            u=np.concatenate([ncc[0][None], u]),
            v=np.concatenate([ncc[1][None], v]),
            values=channels(a),
        )


def report():
    images, _ = detector_images()
    grid = np.indices((100, 100))[::-1].transpose(1, 2, 0).astype(float)
    refs = references(grid)
    tests = [np.indices(images.shape[:2])[0] % 4 == i for i in range(4)]
    folds = [(test, lattice_modes(grid, images[..., 0], ~test)) for test in tests]
    modes = np.mean([q for _, q in folds], axis=0)
    peak0 = spectrum(images, modes)[1][0]
    columns = [
        "input",
        "method",
        "R2_center",
        "R2_taper",
        "R2_wide",
        "streak_ratio",
        "peak_retention",
        "RMS30_pm",
        "RMS35_pm",
        "RMS70_pm",
        "fast70_pm",
        "slow70_pm",
        "tiles_better_than_NCC",
    ]
    out = []
    results = {}
    for key in ["full", "held"]:
        d = np.load(OUT / f"flow_{key}.npz")
        fields = [coords(u, v)[0] for u, v in zip(d["u"], d["v"])]
        if key == "full":
            np.testing.assert_allclose(
                fields[0], np.load(OUT / "estimate.npz")["correction"], atol=1e-5
            )
        for start, n, reg in [(fields[0] * 0, 8, 0.05), (fields[0], 2, 0.2)]:
            fields.append(
                list(refine(d["values"], grid, start, n=n, sigma=1.5, reg=reg))[-1]
            )
        assert np.isfinite(fields).all()
        np.savez(OUT / f"flow_corrections_{key}.npz", names=NAMES, corrections_A=fields)
        results[key] = []
        for name, e in zip(NAMES, fields):
            xy = grid + e / STEP
            bf = LinearNDInterpolator(xy.reshape(-1, 2), images.reshape(10000, -1))(
                grid
            )
            ratio, power, _ = spectrum(bf, modes)
            r2, residual = predict(xy, images, folds, return_residual=True)
            mse = (residual[..., 0] ** 2).reshape(5, 20, 5, 20).mean((1, 3))
            if name == NAMES[0]:
                base = mse
            metrics = [
                *r2,
                ratio[0],
                power[0] / peak0,
                *[rms(e - ref) for ref in refs],
                rms(np.diff(e - refs[-1], axis=1)),
                rms(np.diff(e - refs[-1], axis=0)),
                int((mse < base).sum()),
            ]
            print(key, name, np.round(metrics, 5))
            out.append([key, name, *metrics])
            results[key].append((bf[..., 0], metrics))
        if key == "full":
            ij = np.indices((100, 100)).transpose(1, 2, 0)
            np.savetxt(
                OUT / "positions_multichannel.csv",
                np.concatenate(
                    [ij, grid * STEP, fields[-1], grid * STEP + fields[-1]], axis=2
                ).reshape(-1, 8),
                delimiter=",",
                fmt=["%d", "%d"] + ["%.7f"] * 6,
                header="row,col,nominal_x_A,nominal_y_A,dx_A,dy_A,x_A,y_A",
                comments="",
            )
    with (OUT / "flow_summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(out)
    return results, images[..., 0]


def plot(results, raw):
    """Identically scaled BF crops and two separate accuracy checks."""
    ink, teal, sub = "#123148", "#00786e", "#486579"
    fig = plt.figure(figsize=(12.4, 7.5))

    def label(x, y, t, size=11, c=ink, bold=False):
        fig.text(x, y, t, fontsize=size, color=c, weight="bold" if bold else "normal")

    label(
        0.04,
        0.95,
        "EuAl₄    /    PROBE POSITION ESTIMATION     •     10,000 EXPOSURES",
        10,
        teal,
        True,
    )
    label(
        0.04,
        0.89,
        "Global optical flow and correlation give similar corrections",
        19,
        ink,
        True,
    )
    label(
        0.04,
        0.845,
        "Central BF, identical 48 × 48 crops and display scales. The position estimates here exclude the central detector pixels.",
        11,
        sub,
    )
    lo, hi = np.percentile(raw, [0.3, 99.7])
    names = [
        "Nominal grid",
        "Correlation",
        "Global LK",
        "Dense LK",
        "Correlation + multi-channel",
    ]
    for j, i in enumerate([None, 0, 1, 2, 5]):
        im = raw if i is None else results["held"][i][0]
        ax = fig.add_axes([0.04 + 0.186 * j, 0.52, 0.174, 0.288])
        ax.imshow(
            im[2:50, 26:74], cmap="gray", interpolation="bilinear", vmin=lo, vmax=hi
        )
        ax.axis("off")
        ax.plot([2, 2 + 5 / STEP], [44, 44], lw=2.5, c="w")
        fig.text(
            0.127 + 0.186 * j,
            0.482,
            names[j],
            ha="center",
            weight="bold",
            fontsize=10,
            color=ink,
        )
    label(0.292, 0.407, "Withheld central BF", 12, ink, True)
    label(0.292, 0.375, "Raw prediction R²   •   higher is better", 10, sub)
    label(0.667, 0.407, "Agreement with saved fits", 12, ink, True)
    label(0.667, 0.375, "RMS per coordinate (pm)   •   lower is better", 10, sub)
    for j in (0, 1):
        ax = fig.add_axes([0.292 + 0.375 * j, 0.1, 0.273, 0.25])
        ax.set_ylim(5.5, -0.5)
        ax.set_yticks(range(6), NAMES if j == 0 else [""] * 6)
        ax.tick_params(axis="y", length=0, pad=14, labelcolor=ink)
        ax.tick_params(axis="x", length=0, pad=5, labelcolor=sub)
        ax.spines[:].set_visible(False)
        ax.set_xlim((0.894, 0.937) if not j else (5.85, 10.95))
        ax.set_xticks([0.90, 0.91, 0.92, 0.93] if not j else [6, 7, 8, 9, 10])
        ax.grid(axis="x", color="#dce6e9", lw=0.8)
        for i, (_, m) in enumerate(results["held"]):
            c = teal if i == 5 else ink
            if not j:
                x = m[0]
                shown = f"{x:.4f}"
            else:
                a, b, d = results["full"][i][1][5:8]
                ax.plot([min(a, b, d), max(a, b, d)], [i, i], color=c, lw=1.3)
                ax.scatter(
                    [a, b], [i, i], s=24, facecolor="white", edgecolor=c, zorder=3
                )
                x = d
                shown = f"{d:.2f}"
            ax.scatter(x, i, s=40, color=c, zorder=4)
            ax.annotate(
                shown,
                (x if not j else max(a, b, d), i),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=10,
                color=c,
            )
    label(
        0.04,
        0.016,
        "Bars in the right panel span three reconstructions of this scan. Filled dots show the 70-slice fit. All scale bars are 5 Å.",
        10,
        sub,
    )
    fig.savefig(ROOT / "figures" / "bf_flow_comparison.png", dpi=180)
    fig.savefig(OUT / "flow_preview.png", dpi=92)
    plt.close(fig)


if __name__ == "__main__":
    measure()
    plot(*report())
