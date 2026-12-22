"""Test EuAl4 scan coordinates with fixed virtual BF detectors. Run after bf_motion.py."""

import csv

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from bf_motion import OUT, ROOT, STEP, frames, motion, raw_disc, register
from scipy import fft
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import minimize


def detector_images():
    y, x = np.mgrid[-36:36, -36:36] + 0.5
    r = np.hypot(y, x)
    center = r < 4
    weights = np.stack([center, np.clip((26 - r) / 5, 0, 1), r < 34])
    # One mean raw detector value per exposure for each fixed mask.
    intensities = np.einsum("ijk,ljk->il", raw_disc(), weights)
    return (intensities / weights.sum((1, 2))).reshape(100, 100, 3), center


def lattice_modes(grid, central, train):
    # Refine two visible peaks on training rows using nominal coordinates only.
    xy = grid[train]
    values = central[train] - central[train].mean()

    def objective(q):
        return -abs(np.exp((2j * np.pi) * (xy @ q)) @ values) / len(values)

    peaks = [
        minimize(objective, initial, method="Nelder-Mead", options={"xatol": 1e-8}).x
        for initial in ((0.11, 0.12), (0.12, -0.11))
    ]
    a, b = peaks
    return np.array([a, b, a + b, b - a])


def predict(xy, images, folds, *, return_residual=False):
    """Predict raw intensities from candidate positions, with no regridding."""
    pred = np.empty_like(images)
    for test, freqs in folds:
        phase = xy @ freqs.T * (2 * np.pi)
        design = np.concatenate(
            [np.ones_like(phase[..., :1]), np.cos(phase), np.sin(phase)], axis=2
        )
        coeff = np.linalg.lstsq(design[~test], images[~test], rcond=None)[0]
        pred[test] = design[test] @ coeff
    score = 1 - ((images - pred) ** 2).mean((0, 1)) / images.var((0, 1))
    return (score, images - pred) if return_residual else score


def spectrum(img, modes):
    """Common 96 x 96 interior. Power in high vertical frequency bands and peaks."""
    img = img[2:-2, 2:-2]
    assert np.isfinite(img).all()
    win = np.hanning(len(img))
    tapered = (img - img.mean((0, 1))) * (win[:, None] * win[None, :])[..., None]
    power = abs(fft.fft2(tapered, axes=(0, 1))) ** 2
    fy, fx = np.meshgrid(fft.fftfreq(len(img)), fft.fftfreq(len(img)), indexing="ij")
    dq = np.stack([fx, fy], axis=-1)[:, :, None, :] - np.vstack([modes, -modes])
    main = np.linalg.norm(dq, axis=-1).min(2) < 0.035
    tails = (np.abs(dq[..., 0]).min(2) < 0.025) & (np.abs(fy) > 0.28)
    peaks = power[main].sum(0)
    return power[tails].sum(0) / peaks, peaks, fft.fftshift(power, axes=(0, 1))


def run():
    d = np.load(OUT / "estimate.npz")
    grid = d["grid"] / STEP
    e = d["correction"] / STEP
    images, mask = detector_images()
    held = motion(*register(frames(exclude=mask)))[0] / STEP
    fields = {
        "nominal": np.zeros_like(e),
        "corrected": e,
        "shifted_control": np.roll(e, 37, axis=0),
        "excluded_center": held,
    }
    tests = [np.indices(images.shape[:2])[0] % 4 == i for i in range(4)]
    folds = [(test, lattice_modes(grid, images[..., 0], ~test)) for test in tests]
    modes = np.mean([q for _, q in folds], axis=0)
    print("Frequencies", modes)
    print(
        "Withheld center, coordinate difference (pm)",
        np.sqrt(np.mean((e - held) ** 2)) * 100 * STEP,
    )
    bf = {}
    spectra = {}
    summary = {}
    peak0 = spectrum(images, modes)[1]
    with (OUT / "bf_validation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["positions", "detector", "raw_R2", "streak_to_peak", "relative_peak_power"]
        )
        for key, field in fields.items():
            xy = grid + field
            if key == "nominal":
                bf[key] = images
            else:
                bf[key] = LinearNDInterpolator(
                    xy.reshape(-1, 2), images.reshape(10000, -1)
                )(grid)
            r2 = predict(xy, images, folds)
            ratio, peaks, spectra[key] = spectrum(bf[key], modes)
            summary[key] = (r2, ratio, peaks / peak0)
            for j, name in enumerate(("center", "registration", "wide")):
                row = [key, name, r2[j], ratio[j], peaks[j] / peak0[j]]
                writer.writerow(row)
                print(key, name, np.round(row[2:], 4))
                if key in ("nominal", "corrected"):
                    tifffile.imwrite(
                        OUT / f"bf_{name}_{key}.tif",
                        bf[key][2:-2, 2:-2, j].astype("f"),
                        photometric="minisblack",
                        metadata={"axes": "YX", "step_A": STEP},
                    )
    return bf, spectra, summary


def plot(bf, spectra, summary):
    ink, sub, teal = "#142c40", "#476378", "#007c78"
    fig = plt.figure(figsize=(12, 10.7))

    def label(x, y, t, size=11, c=ink, bold=False):
        fig.text(x, y, t, fontsize=size, color=c, weight="bold" if bold else "normal")

    label(
        0.048,
        0.958,
        "EuAl₄    /    VIRTUAL BRIGHT FIELD     •     49.9 pm SCAN STEP",
        10,
        teal,
        True,
    )
    label(0.048, 0.914, "Corrected positions reduce scan-line jitter", 21, ink, True)
    label(
        0.048,
        0.881,
        "Fixed central aperture, radius 4 detector pixels. Each row uses the same display scale across all three columns.",
        11,
        sub,
    )
    lo, hi = np.percentile(bf["nominal"][..., 0], [0.3, 99.7])
    peak = spectra["nominal"][..., 0].max()
    for j, (key, name) in enumerate(
        zip(
            ("nominal", "corrected", "shifted_control"),
            ("Nominal grid", "Estimated positions", "Control • offsets rolled 37 rows"),
        )
    ):
        x = 0.049 + 0.311 * j
        label(x, 0.832, name, 12, teal if j == 1 else ink, True)
        for i, im in enumerate(
            (
                bf[key][2:-2, 2:-2, 0],
                bf[key][2:50, 26:74, 0],
                10 * np.log10(np.maximum(spectra[key][..., 0] / peak, 1e-12)),
            )
        ):
            ax = fig.add_axes([x, 0.58 - 0.258 * i, 0.245, 0.245])
            ax.axis("off")
            if i == 2:
                ax.imshow(im, cmap="inferno", vmin=-53, vmax=0, interpolation="nearest")
            else:
                ax.imshow(im, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
                if i == 0:
                    ax.add_patch(
                        plt.Rectangle(
                            (23.5, -0.5),
                            48,
                            48,
                            fill=False,
                            ec="#68edce",
                            lw=1.2,
                            clip_on=False,
                        )
                    )
                else:
                    ax.plot(
                        [2, 2 + 5 / STEP],
                        [44.7, 44.7],
                        c="white",
                        lw=2.8,
                        solid_capstyle="butt",
                    )
                    ax.text(
                        2,
                        42.9,
                        "5 Å",
                        color="white",
                        weight="bold",
                        size=9,
                        bbox={"color": "black", "alpha": 0.6, "pad": 1, "ec": "none"},
                    )
        r2, ratio, _ = summary[key]
        label(
            x,
            0.035,
            f"Raw R²  {r2[0]:.3f}     Streak / peak  {ratio[0]:.2%}",
            10,
            teal if j == 1 else ink,
            True,
        )
    for k, t in enumerate(["96 × 96 interior", "48 × 48 detail", "FFT power (dB)"]):
        fig.text(
            0.025,
            0.702 - 0.258 * k,
            t,
            rotation=90,
            ha="center",
            va="center",
            size=10,
            color=sub,
        )
    fig.savefig(ROOT / "figures" / "bf_validation.png", dpi=180)
    fig.savefig(OUT / "bf_preview.png", dpi=90)
    plt.close(fig)

    # Also show exactly the tapered region that supplied the registration template.
    fig, axs = plt.subplots(2, 2, figsize=(9, 9.6))
    fig.subplots_adjust(
        left=0.065, right=0.97, bottom=0.06, top=0.866, hspace=0.085, wspace=0.045
    )
    fig.text(
        0.064,
        0.953,
        "Virtual BF from the registration region",
        size=19,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.064,
        0.92,
        "Same detector mask and intensity scale. The template tapers from radius 21 to 26 pixels.",
        size=10,
        color=sub,
    )
    lo, hi = np.percentile(bf["nominal"][..., 1], [0.3, 99.7])
    for j, key in enumerate(("nominal", "corrected")):
        axs[0, j].set_title(
            ["Nominal grid", "Estimated positions"][j], size=12, color=ink
        )
        for i, img in enumerate((bf[key][2:-2, 2:-2, 1], bf[key][2:50, 26:74, 1])):
            ax = axs[i, j]
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
            ax.axis("off")
            if not i:
                ax.add_patch(
                    plt.Rectangle(
                        (23.5, -0.5),
                        48,
                        48,
                        fill=False,
                        ec="#68edce",
                        lw=1.3,
                        clip_on=False,
                    )
                )
    fig.text(
        0.065,
        0.024,
        "The lower panels enlarge the outlined area. No scan-space smoothing was applied before regridding.",
        size=10,
        color=sub,
    )
    fig.savefig(ROOT / "figures" / "bf_registration_region.png", dpi=180)
    fig.savefig(OUT / "bf_region_preview.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    plot(*run())
