"""Draw a schematic of the global Lucas–Kanade estimator with a dataset 12 example."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bf_test"
INK, MUTED, RULE = "#112e43", "#476276", "#cddce1"
TEAL, ORANGE, VIOLET = "#007b76", "#c15523", "#7352a4"
GOLD = "#ffda53"


def example():
    with np.load(DATA / "flow_full.npz") as d:
        # Index 1 is global LK in the flow benchmark, in detector (x,y).
        fast, slow = d["u"][1], d["v"][1]
    basis = np.stack([a.mean((0, 1)) for a in (fast, slow)])
    shift = fast[50, 50]
    step = shift @ np.linalg.inv(basis) * 49.9
    xy = np.loadtxt(DATA / "positions_optical_flow.csv", delimiter=",", skiprows=1)
    xy = xy[:, -2:].reshape(100, 100, 2) * 100
    return shift, step, xy


def draw():
    shift, step, xy = example()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "mathtext.fontset": "dejavusans",
        }
    )
    fig = plt.figure(figsize=(15.3, 7.9))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1530), ylim=(790, 0), aspect="equal")
    ax.axis("off")

    def text(x, y, s, size=12, c=INK, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=c,
            ha=align,
            va="center",
            fontweight="bold" if bold else "normal",
            zorder=10,
        )

    def line(p, q, c=RULE, width=1, style="-", z=2):
        ax.plot(
            *np.array([p, q]).T,
            color=c,
            lw=width,
            ls=style,
            zorder=z,
            solid_capstyle="round",
        )

    def arrow(p, q, c=INK, width=2.0, scale=15):
        ax.annotate(
            "",
            q,
            p,
            arrowprops={
                "arrowstyle": "-|>",
                "color": c,
                "lw": width,
                "mutation_scale": scale,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=8,
        )

    def dot(p, r, c, edge="none", lw=1, z=6):
        ax.add_patch(Circle(p, r, fc=c, ec=edge, lw=lw, zorder=z))

    text(44, 35, "4D-STEM     /     GLOBAL LUCAS–KANADE OPTICAL FLOW", 11, TEAL, True)
    text(42, 85, "How bright-field texture reveals probe motion", 26, INK, True)
    line((44, 125), (1486, 125))
    for x, num, name in [
        (44, "01", "Track the disc interior"),
        (618, "02", "Fit one shared shift"),
        (1060, "03", "Correct the scan grid"),
    ]:
        text(x, 166, num, 13, TEAL, True)
        text(x + 42, 166, name, 16, INK, True)
    for x in (587, 1030):
        line((x, 151), (x, 603))
    # Two idealized exposures. Translate the specimen texture under a fixed aperture.
    centers = np.array([[160, 333], [428, 333]])
    offset = shift * 27
    points = np.array(
        [
            [-44, -48],
            [51, -32],
            [-14, 45],
            [60, 65],
            [-90, 17],
            [5, -102],
            [93, -93],
            [-112, -88],
            [-82, 101],
            [135, 4],
            [32, -147],
            [-5, -22],
        ]
    )
    yy, xx = np.mgrid[-118:118:500j, -118:118:500j]
    radius = np.hypot(xx, yy)
    for j, (cx, cy) in enumerate(centers):
        dx, dy = j * offset
        field = np.zeros_like(xx)
        for k, (u, v) in enumerate(points):
            dist2 = (xx - u - dx) ** 2 + (yy - v - dy) ** 2
            sigma = [16, 17, 19, 14, 15][k % 5]
            field += (0.97 - 0.09 * (k % 4)) * np.exp(-dist2 / (2 * sigma**2))
        shade = (0.07 + 0.93 * field.clip(0, 1)) * np.where(radius < 85, 1, 0.52)
        low = np.array([10, 33, 52])
        rgb = low + shade[..., None] * (np.array([234, 248, 249]) - low)
        img = ax.imshow(
            rgb.astype("uint8"),
            extent=(cx - 118, cx + 118, cy + 118, cy - 118),
            origin="upper",
            zorder=1,
        )
        img.set_clip_path(Circle((cx, cy), 118, transform=ax.transData))
        ax.add_patch(
            Circle(
                (cx, cy), 85, fill=False, ec="#e2f4f9", ls=(0, (3, 3)), lw=1.1, zorder=3
            )
        )
        text(cx, 479, ["Exposure i", "Exposure j"][j], 12, INK, True, "center")
    # Three idealized brightness gradients, shown as small colored arrows.
    samples = [
        (np.array([-60, -48]), np.array([1.0, 0.0]), TEAL, "A"),
        (np.array([-14, 64]), np.array([0.0, -1.0]), ORANGE, "B"),
        (np.array([65, -46]), np.array([-1.0, 1.0]) / np.sqrt(2), VIOLET, "C"),
    ]
    for pos, g, col, letter in samples:
        p = centers[0] + pos
        arrow(p, p + g * 25, "white", 4, 15)
        arrow(p, p + g * 25, col, 2.7, 12)
        dot(p, 10, col, "white", 1.1, 9)
        text(*p, letter, 9, "white", True, "center")
    p = centers[1] + points[1]
    q = p + offset
    ax.add_patch(Circle(p, 10, fill=False, ec=GOLD, ls="--", lw=1.5, zorder=5))
    dot(q, 9, "none", GOLD, 2)
    arrow(p + 0.22 * offset, q - 0.20 * offset, GOLD, 2.8, 14)
    text(p[0] + 8, p[1] + 29, "v", 15, GOLD, True)
    arrow((288, 333), (300, 333), MUTED, 1.5, 12)
    text(44, 524, "The aperture stays fixed. Texture moves inside it.", 12, INK, True)
    text(44, 556, "Track brightness changes inside the dashed circle.", 11.5, MUTED)
    text(44, 584, "The colored arrows show three intensity gradients.", 11.5, MUTED)

    # Shift space. Each idealized pixel fixes only the component along its gradient.
    origin = np.array([903.0, 284.0])
    target = origin + shift * 86
    arrow((650, origin[1]), (983, origin[1]), "#8da5b3", 1.4, 12)
    arrow((origin[0], 213), (origin[0], 444), "#8da5b3", 1.4, 12)
    text(994, 281, "$v_x$", 13, MUTED)
    text(923, 439, "$v_y$", 13, MUTED)
    text(914, 264, "0", 11, MUTED)
    for (_, g, col, letter), (a, b) in zip(
        samples, [(-135, 57), (-103, 172), (-55, 106)]
    ):
        tangent = np.array([-g[1], g[0]])
        start = target + a * tangent
        end = target + b * tangent
        line(start, end, col, 1.9)
        loc = start if letter != "C" else end
        dot(loc, 12, col)
        text(*loc, letter, 10, "white", True, "center")
    dot(origin, 4, INK)
    arrow(origin, target, INK, 2.7, 18)
    dot(target, 6, INK, "white", 1.2, 9)
    text(842, 310, "$\\mathbf{v}$", 17, INK, True)
    text(
        814, 479, r"$I_x v_x + I_y v_y \,\approx\, I_i - I_j$", 15, INK, False, "center"
    )
    text(618, 524, "Each pixel gives a line of possible shifts.", 12, INK, True)
    text(618, 556, "Fit the shift by least squares and realign", 11.5, MUTED)
    text(618, 584, "the two images at each of six iterations.", 11.5, MUTED)

    # Actual fitted positions at their physical scale relative to the nominal grid.
    def page(a):
        return (a / 49.9 - [50.5, 50]) * 49 + [1268, 336]

    for i in range(48, 53):
        line(page(np.array([48, i]) * 49.9), page(np.array([53, i]) * 49.9), "#dce6ea")
    for j in range(48, 54):
        line(page(np.array([j, 48]) * 49.9), page(np.array([j, 52]) * 49.9), "#dce6ea")
    for i in range(48, 53):
        for j in range(48, 54):
            a = page(np.array([j, i]) * 49.9)
            b = page(xy[i, j])
            line(a, b, MUTED, 1.2)
            dot(a, 4.7, "white", "#8297a4", 1.1)
            dot(b, 5.4, TEAL, "white", 0.65)
    a, b = page(xy[50, 50]), page(xy[50, 51])
    arrow(a + [7, 0], b - [7, 0], INK, 2.1, 14)
    text(a[0], a[1] - 20, "i", 12, TEAL, True, "center")
    text(b[0], b[1] - 20, "j", 12, TEAL, True, "center")
    dot((1125, 483), 5, "white", "#8297a4", 1.1)
    text(1139, 483, "Nominal", 11)
    dot((1284, 483), 5.4, TEAL)
    text(1298, 483, "Corrected", 11)
    text(1060, 524, "Convert detector shifts to scan steps.", 12, INK, True)
    text(1060, 556, "Fit all horizontal and vertical neighbors", 11.5, MUTED)
    text(1060, 584, "together, with a penalty for grid deviations.", 11.5, MUTED)

    ax.add_patch(Rectangle((0, 628), 1530, 162, fc="#edf5f5", ec="none"))
    text(
        44,
        656,
        "EuAl₄     /     ROW 50, COLUMNS 50 → 51     /     NOMINAL STEP 49.9 pm",
        10.5,
        TEAL,
        True,
    )

    def pair(v, digits):
        return ("(" + ",  ".join(f"{x:+.{digits}f}" for x in v) + ")").replace("-", "−")

    for x, title, v, unit, digits in [
        (44, "Detector shift (x, y)", shift, "px", 2),
        (618, "Calibrated step (x, y)", step, "pm", 1),
        (1060, "Step after the grid fit (x, y)", xy[50, 51] - xy[50, 50], "pm", 1),
    ]:
        text(x, 691, title, 11, MUTED)
        text(x, 725, pair(v, digits) + " " + unit, 16, INK, True)
    text(
        44,
        766,
        "Discs and gradient constraints are schematic. The grid and numerical example use measured data with x right and y down.",
        10,
        MUTED,
    )
    for ext in ("png", "svg"):
        fig.savefig(ROOT / "figures" / f"bf_optical_flow.{ext}", dpi=180)
    fig.savefig(DATA / "flow_schematic_preview.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    draw()
