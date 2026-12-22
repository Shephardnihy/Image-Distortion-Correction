"""Check the BF-only estimates against saved fits and generate the two figures."""

import h5py
import matplotlib.pyplot as plt
import numpy as np
from bf_motion import DATA, OUT, ROOT, STEP, peak
from matplotlib.patches import Circle

INK, SUB, TEAL, RED, GOLD = "#122d43", "#476378", "#007c78", "#ba4425", "#ffce52"


def rms(x):
    return 100 * np.sqrt(np.nanmean(x**2))


def compare(label, est, ref):
    ok = np.isfinite(est) & np.isfinite(ref)
    print(
        label,
        "grid, BF (pm), r",
        np.round(
            [rms(ref[ok]), rms((est - ref)[ok]), np.corrcoef(est[ok], ref[ok])[0, 1]], 3
        ),
    )


def benchmark():
    d = np.load(OUT / "estimate.npz")
    du, dv, e, grid = (d[k] for k in ("du", "dv", "correction", "grid"))
    print("mean shifts (dy, dx)", d["basis"])
    print("rejected pairs", np.isnan(du[..., 0]).sum(), np.isnan(dv[..., 0]).sum())
    print("loop rms", rms(du[:-1] + dv[:, 1:] - du[1:] - dv[:, :-1]))
    odd, even = [np.nanmean(dv[:, i::2], 1) for i in (1, 0)]
    compare("odd/even", odd, even)
    print("per component r", [np.corrcoef(odd[:, j], even[:, j])[0, 1] for j in (0, 1)])
    refs = []
    for path in sorted(DATA.glob("*/*/model_iter0200.hdf5")):
        print(path)
        with h5py.File(path) as h:
            xy = (
                h["model_attributes/crop_pos"][:]
                + h["optimizable_tensors/probe_pos_shifts"][:]
            )
            xy = xy.reshape(100, 100, 2) * h["model_attributes/dx"][()]
        # Match the two mean step vectors to nominal scan axes, as for the BF data.
        basis = np.array([np.diff(xy, axis=i).mean((0, 1)) for i in (1, 0)])
        ref = xy @ np.linalg.inv(basis) * STEP - grid
        ref -= ref.mean((0, 1))
        refs.append(ref)
        ru, rv = np.diff(ref, axis=1), np.diff(ref, axis=0)
        compare("fast", du, ru)
        compare("slow", dv, rv)
        compare("row mean", np.nanmean(dv, 1), rv.mean(1))
        compare("unregularized", d["unregularized"], ref)
        compare("positions", e, ref)
        print(
            "per component", rms(e[..., 0] - ref[..., 0]), rms(e[..., 1] - ref[..., 1])
        )
    print("fit spread", [rms(a - b) for i, a in enumerate(refs) for b in refs[i + 1 :]])
    return e, refs[-1], dv


def setup():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bbccd3",
            "svg.fonttype": "none",
        }
    )


def save(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(ROOT / "figures" / f"{name}.{ext}", dpi=180)
    fig.savefig(OUT / f"{name}.png", dpi=92)


def schematic():
    fig = plt.figure(figsize=(13, 6.25))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 130), ylim=(0, 62.5), aspect="equal")
    ax.axis("off")

    def txt(x, y, t, size=12, c=INK, b=False, h="left"):
        ax.text(
            x,
            y,
            t,
            ha=h,
            va="center",
            fontsize=size,
            color=c,
            weight="bold" if b else "normal",
        )

    def arrow(x1, x2, y, c):
        ax.annotate(
            "",
            (x2, y),
            (x1, y),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 2.3,
                "color": c,
                "mutation_scale": 17,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )

    txt(4, 58.3, "4D-STEM     /     DEFOCUSED PROBE", 10, TEAL, True)
    txt(
        4,
        53,
        "A probe step shifts the texture inside the bright-field disc",
        21,
        INK,
        True,
    )
    txt(4, 46.4, "A    Specimen plane", 14, INK, True)
    txt(58, 46.4, "B    Detector plane", 14, INK, True)
    ax.plot([54, 54], [14, 47], color="#c8d7de", lw=0.9)
    rad = 12.5
    yc = 29.5
    for i, (cx, c) in enumerate([(22, TEAL), (34, RED)]):
        ax.add_patch(Circle((cx, yc), rad, fc=c, ec="none", alpha=0.08))
        ax.add_patch(
            Circle((cx, yc), rad, fc="none", ec=c, lw=1.9, ls="--" if not i else "-")
        )
    # Each detector disc shows exactly the same lattice cropped about its own probe.
    for cx in [73, 110]:
        ax.add_patch(Circle((cx, yc), rad, fc=INK, ec=INK))
    for j in range(-3, 4):
        for i in range(-5, 6):
            x = 28 + 4.65 * i + 1.25 * j
            y = yc + 3.2 + 4.6 * j
            if not (6 < x < 50 and 16.8 < y < 42.2):
                continue
            gold = i == j == 0
            radius = 1.12 if gold else 0.43 + 0.19 * ((i + 2 * j) % 3)
            ax.add_patch(
                Circle(
                    (x, y),
                    radius,
                    fc=GOLD if gold else "#8ca4b4",
                    ec=INK if gold else "none",
                    lw=1.1,
                )
            )
            for cx, probe in [(73, 22), (110, 34)]:
                if np.hypot(x - probe, y - yc) < rad - radius:
                    ax.add_patch(
                        Circle(
                            (cx + x - probe, y), radius, fc=GOLD if gold else "#c8dae4"
                        )
                    )
    for cx, c, label in [(22, TEAL, "1"), (34, RED, "2")]:
        ax.plot(cx, yc, "o", ms=15, color=c)
        txt(cx, yc, label, 9, "white", True, "center")
    arrow(23.6, 32.4, yc, INK)
    txt(28, 14.7, "Probe moves right", 12, TEAL, True, "center")
    for cx, c, label in [(73, TEAL, "Exposure 1"), (110, RED, "Exposure 2")]:
        ax.plot(cx, yc, marker="+", ms=11, mew=1.4, color="white")
        txt(cx, 14.7, label, 12, c, True, "center")
    ax.add_patch(Circle((116, 32.7), 1.12, fc="none", ec=GOLD, ls="--", lw=1.3))
    arrow(114.3, 105.8, 32.7, GOLD)
    ax.axhspan(0, 10.8, fc="#eff5f7")
    txt(4, 7.3, "The gold site stays fixed in the specimen.", 12, INK, True)
    txt(4, 3.4, "The circles outline two overlapping probe footprints.", 11, SUB)
    txt(58, 7.3, "Its image moves left relative to the disc center (+).", 12, INK, True)
    txt(
        58,
        3.4,
        "Illustrative sign and scale. Reversing defocus reverses the shift.",
        11,
        SUB,
    )
    save(fig, "bf_probe_motion")


def evidence(e, ref, dv):
    fig = plt.figure(figsize=(12, 8.4))

    def title(x, y, t, size, c=INK):
        fig.text(x, y, t, weight="bold", size=size, color=c)

    title(
        0.05,
        0.948,
        "EuAl₄    /    DATASET 12     •     100 × 100 SCAN     •     49.9 pm NOMINAL STEP",
        10,
        TEAL,
    )
    title(
        0.05, 0.894, "Bright-field motion captures the line-to-line scan distortion", 19
    )
    title(0.05, 0.833, "A    Mean correlation by detector shift", 12)
    title(0.535, 0.833, "B    Average change between adjacent rows", 12)
    scores = np.load(OUT / "scores.npz")
    for j, key in enumerate(("fast", "slow")):
        ax = fig.add_axes([0.063 + 0.226 * j, 0.562, 0.168, 0.24])
        s = scores[key].mean((0, 1))
        y, x = peak(s)
        im = ax.imshow(
            s,
            cmap="magma",
            extent=(-6.5, 6.5, 6.5, -6.5),
            vmin=-0.18,
            vmax=0.75,
            interpolation="bilinear",
        )
        ax.plot([0, x], [0, y], color="white", lw=1.25)
        ax.plot(0, 0, "+", color="white", ms=8)
        ax.plot(x, y, "o", mfc="none", mec=INK, ms=8, mew=1.6)
        ax.set(xticks=[-6, 0, 6], yticks=[-6, 0, 6])
        ax.tick_params(labelsize=9)
        ax.set_xlabel(("Fast" if j == 0 else "Slow") + " step (pixels)")
    cbar = fig.colorbar(
        im,
        cax=fig.add_axes([0.105, 0.478, 0.31, 0.012]),
        orientation="horizontal",
        ticks=[-0.1, 0.1, 0.3, 0.5, 0.7],
    )
    cbar.ax.tick_params(labelsize=8)
    for j in (0, 1):
        ax = fig.add_axes([0.59, 0.649 - j * 0.16, 0.36, 0.125])
        ax.axhline(0, color="#d4e0e4")
        for z, c, label, style in [
            (np.diff(ref, axis=0), RED, "Saved fit", "-"),
            (dv, TEAL, "Disc estimate", "--"),
        ]:
            ax.plot(
                np.arange(1, 100),
                100 * np.nanmean(z[..., j], 1),
                style,
                lw=1.4,
                color=c,
                label=label,
            )
        ax.set_ylabel(("x" if not j else "y") + " (pm)")
        ax.set_xlim(1, 99)
        ax.tick_params(labelsize=9)
        if not j:
            ax.legend(
                frameon=False,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.93),
                ncol=2,
                fontsize=9,
            )
            ax.set_xticks([])
        else:
            ax.set_xlabel("Row transition")
    title(
        0.05,
        0.382,
        "C    Position correction along the slow axis, relative to the nominal grid",
        12,
    )
    for j, (m, name) in enumerate(
        [(e, "Disc estimate"), (ref, "Saved 70-slice fit"), (e - ref, "Difference")]
    ):
        ax = fig.add_axes([0.059 + 0.248 * j, 0.113, 0.184, 0.23])
        im = ax.imshow(
            100 * m[..., 1], cmap="RdBu_r", vmin=-35, vmax=35, interpolation="nearest"
        )
        ax.set(xticks=[], yticks=[])
        ax.set_xlabel(name, fontsize=10)
    fig.colorbar(im, cax=fig.add_axes([0.753, 0.113, 0.013, 0.23]), ticks=[-35, 0, 35])
    title(0.821, 0.304, "RMS difference", 11)
    fig.text(0.821, 0.266, "Both axes, per\ncomponent", size=10, color=SUB, va="top")
    title(0.821, 0.173, f"Grid    {rms(ref):.1f} pm", 11, RED)
    title(0.821, 0.13, f"Disc      {rms(e - ref):.1f} pm", 11, TEAL)
    fig.text(
        0.05,
        0.025,
        "All displacements are in pm unless labeled. The saved reconstruction uses the same scan and serves as a comparison only.",
        size=10,
        color=SUB,
    )
    save(fig, "bf_eual4_check")


if __name__ == "__main__":
    setup()
    schematic()
    evidence(*benchmark())
