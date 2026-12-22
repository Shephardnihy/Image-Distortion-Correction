"""Plot the measured-scan position estimates from bf_flow.py in the scan axes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "bf_test"
INK = "#132f45"
SUB = "#496477"
TEAL = "#007a75"
ORANGE = "#c64119"


def read_positions():
    data = np.loadtxt(OUT / "positions_multichannel.csv", skiprows=1, delimiter=",")
    assert data.shape == (10000, 8) and np.isfinite(data).all()
    data = data.reshape(100, 100, 8)
    np.testing.assert_array_equal(
        data[..., :2], np.indices((100, 100)).transpose(1, 2, 0)
    )
    grid, delta, xy = np.split(data[..., 2:], 3, axis=2)
    np.testing.assert_allclose(grid + delta, xy, atol=2e-7)
    return grid, 100 * delta, xy


def main():
    grid, delta, xy = read_positions()
    radius = np.linalg.norm(delta, axis=-1)
    step = grid[0, 1, 0]
    low, high = 44, 56
    roi = np.s_[low:high, low:high]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#adbfca",
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(13.5, 7.6))

    def label(x, y, s, size=11, c=INK, weight="normal"):
        fig.text(x, y, s, fontsize=size, color=c, weight=weight)

    label(
        0.062,
        0.944,
        "EuAl₄     /     4D-STEM      •      CORRELATION + MULTI-CHANNEL REFINEMENT",
        10,
        TEAL,
        "bold",
    )
    label(0.062, 0.879, "Corrected probe positions", 24, INK, "bold")
    label(
        0.062,
        0.831,
        "100 × 100 scan     ·     49.9 pm nominal step     ·     x increases to the right and y increases downward",
        12,
        SUB,
    )
    label(0.062, 0.763, "A    All 10,000 estimated positions", 14, INK, "bold")
    label(0.561, 0.763, "B    Center of the scan", 14, INK, "bold")
    left, right = [fig.add_axes([x, 0.186, 0.395, 0.547]) for x in (0.062, 0.561)]
    for ax in [left, right]:
        ax.set_aspect("equal")
        ax.set_xlabel("Fast scan, x (Å)")
        ax.set_ylabel("Slow scan, y (Å)")
        ax.tick_params(length=3)
    # Use matched physical scales in x and y in both panels.
    sc = left.scatter(
        *xy.reshape(-1, 2).T,
        c=radius.ravel(),
        s=4.3,
        linewidths=0,
        cmap="viridis_r",
        vmin=0,
        vmax=65,
    )
    left.set(xlim=(-0.65, 50.05), ylim=(50.05, -0.65))
    start, stop = (low - 0.5) * step - 0.18, (high - 0.5) * step + 0.18
    for c, lw in [("white", 3.6), (ORANGE, 1.9)]:
        left.add_patch(
            Rectangle(
                (start, start), stop - start, stop - start, fill=False, ec=c, lw=lw
            )
        )
    g = grid[roi].reshape(-1, 2)
    p = xy[roi].reshape(-1, 2)
    ticks = np.arange(low, high) * step
    for t in ticks:
        right.axvline(t, color="#e1e9eb", lw=0.6, zorder=0)
        right.axhline(t, color="#e1e9eb", lw=0.6, zorder=0)
    right.add_collection(
        LineCollection(np.stack((g, p), axis=1), colors=INK, linewidths=1.1)
    )
    right.scatter(*g.T, s=23, facecolor="white", edgecolor="#7a8d9c", lw=1.1, zorder=3)
    right.scatter(*p.T, s=24, color=TEAL, lw=0.4, edgecolor="white", zorder=4)
    right.set(xlim=(start, stop), ylim=(stop, start))
    for spine in right.spines.values():
        spine.set_color(ORANGE)
    bar = fig.colorbar(
        sc,
        cax=fig.add_axes([0.062, 0.082, 0.19, 0.015]),
        orientation="horizontal",
        ticks=[0, 15, 30, 45, 65],
    )
    bar.ax.tick_params(labelsize=9, length=2)
    bar.outline.set_visible(False)
    label(0.268, 0.075, "Shift magnitude (pm)", 10, SUB)
    key = fig.add_axes([0.56, 0.047, 0.405, 0.074])
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.axis("off")
    key.scatter(0.02, 0.5, s=34, facecolor="white", edgecolor="#7a8d9c", lw=1.2)
    key.scatter(0.302, 0.5, s=34, color=TEAL)
    for x, t in [
        (0.045, "Nominal"),
        (0.33, "Corrected"),
        (0.615, "Shifts at true scale"),
    ]:
        key.text(x, 0.5, t, va="center", fontsize=11, color=SUB)
    fig.savefig(ROOT / "figures" / "bf_positions.png", dpi=200)
    fig.savefig(ROOT / "figures" / "bf_positions.svg")
    fig.savefig(OUT / "bf_positions_preview.png", dpi=90)
    plt.close(fig)

    fig = plt.figure(figsize=(11.4, 5.9))
    label(0.069, 0.915, "Probe displacement from the nominal grid", 19, INK, "bold")
    label(
        0.069,
        0.857,
        "EuAl₄    /    100 × 100 scan     ·     Positive shifts point right in x and down in y.",
        11,
        SUB,
    )
    rms = np.sqrt(np.mean(delta**2, axis=(0, 1)))
    for j, name in enumerate(("Fast axis, Δx", "Slow axis, Δy")):
        ax = fig.add_axes([0.065 + 0.418 * j, 0.122, 0.35, 0.61])
        im = ax.imshow(
            delta[..., j], cmap="RdBu_r", vmin=-65, vmax=65, interpolation="nearest"
        )
        ax.set_title(
            f"{name}      •      {rms[j]:.1f} pm RMS", size=12, color=INK, pad=10
        )
        ax.set_xlabel("Scan column")
        ax.set_ylabel("Scan row")
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.872, 0.122, 0.018, 0.61]),
        ticks=[-60, -40, -20, 0, 20, 40, 60],
    )
    bar.set_label("Displacement (pm)")
    fig.savefig(ROOT / "figures" / "bf_displacements.png", dpi=185)
    fig.savefig(OUT / "bf_displacements_preview.png", dpi=84)
    plt.close(fig)


if __name__ == "__main__":
    main()
