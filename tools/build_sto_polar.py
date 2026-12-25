"""Build the periodic [001] SrTiO3 polar-domain schematic with ASE.

Run python tools/build_sto_polar.py from the project root.
View with x right and y down. Each Ti column has a constant shift through z.
This is an imposed displacement pattern without structural relaxation.
"""
import argparse
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write


def build_supercell(domain_cells=12, cells_z=26, shift_pm=10.0, a=3.905):
    """Build two opposite stripes in a square periodic cell. Lengths in Å."""
    if domain_cells < 1 or cells_z < 1:
        raise ValueError("Domain width and thickness must be positive cell counts")
    if not np.isfinite(a) or a <= 0 or not 0 <= shift_pm < 50 * a:
        raise ValueError("Require a positive lattice constant and 0 <= shift < a/2")

    # Match the simulation's quarter-cell z offset from the slice boundary.
    unit = Atoms(
        "SrTiO3",
        scaled_positions=[
            (0, 0, 0.25), (0.5, 0.5, 0.75), (0.5, 0.5, 0.25),
            (0, 0.5, 0.75), (0.5, 0, 0.75),
        ],
        cell=[a] * 3,
        pbc=True,
    )
    n = 2 * domain_cells
    tile = unit.repeat((n, 1, 1))
    ti = tile.numbers == 22
    # Stripe walls run parallel to y. Positive y points down in the preview.
    shifts = np.zeros_like(tile.positions)
    shifts[ti, 1] = np.where(tile.positions[ti, 0] < a * domain_cells, 1, -1) * shift_pm / 100
    tile.positions += shifts
    tile.new_array("shift_A", shifts)
    tile.info.update(domain_cells=domain_cells, shift_pm=shift_pm, a_A=a)
    return tile.repeat((1, n, cells_z))


def column_map(atoms):
    """Return Ti shifts in pm indexed by [row y, column x, component (dx, dy)]."""
    a = atoms.info["a_A"]
    nx, ny = np.rint(atoms.cell.lengths()[:2] / a).astype(int)
    ti = (atoms.numbers == 22) & (atoms.positions[:, 2] < a)
    shifts = atoms.arrays["shift_A"][ti, :2]
    x, y = np.floor((atoms.positions[ti, :2] - shifts) / a).astype(int).T
    result = np.zeros((ny, nx, 2))
    result[y, x] = shifts * 100
    return result


def preview(atoms, field, prefix):
    import matplotlib.pyplot as plt

    n = len(field)
    w = atoms.info["domain_cells"]
    a = atoms.info["a_A"] / 10
    ink = "#172f45"
    fig = plt.figure(figsize=(11, 6.8))
    ax = fig.add_axes([.07, .08, .51, .81], aspect="equal", xlim=(0, n), ylim=(n, 0))
    ax.axis("off")
    y, x = np.indices((n, n))
    for i in range(2):
        ax.axvspan(i*w, (i+1)*w, color=("#dff4f1", "#ffecda")[i % 2])
    sy, sx = np.indices((n+1, n+1))
    ax.scatter(sx, sy, s=4, c=ink, clip_on=False)
    magnitude = atoms.info["shift_pm"]
    if magnitude:
        ax.quiver(x+.5, y+.5, field[..., 0], field[..., 1], pivot="middle",
                  angles="xy", scale_units="xy", scale=magnitude/.66, units="xy",
                  width=.065, color=np.where(field[..., 1].ravel()>0, "#047776", "#b25414"))
    for i in range(3):
        ax.axvline(i*w, color=ink, lw=.8, ls="--" if i == 1 else "-")
    for row in (0, n):
        ax.axhline(row, color=ink, lw=.8)
    for row, length, caption, offset in [
        (-.055, 1, f"Supercell   ·   {n}a = {n*a:.3f} nm", -.035),
        (1.045, w/n, f"Stripe width   ·   {w}a = {w*a:.3f} nm", .03),
    ]:
        ax.annotate("", (length, 1-row), (0, 1-row), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="<->", color=ink, lw=1.5))
        ax.text(length/2 if length == 1 else length+.02, 1-row-offset if length == 1 else 1-row,
                caption, transform=ax.transAxes, ha="center" if length == 1 else "left",
                va="center", color=ink, weight="bold", fontsize=12)
    def label(h, text, size=12, bold=False):
        fig.text(.63, h, text, color=ink, fontsize=size, weight="bold" if bold else "normal")
    label(.865, "SrTiO₃ polar stripes", 19, True)
    label(.81, f"[001] projection   •   a = {10*a:g} Å")
    label(.70, "Periodic supercell", 14, True)
    label(.645, f"{n} × {n} × {round(atoms.cell[2,2]/(10*a))} unit cells")
    label(.597, " × ".join(f"{v/10:.3f}" for v in atoms.cell.lengths()) + " nm")
    label(.50, "Two opposite domains", 14, True)
    label(.445, f"Each stripe   {w*a:.3f} × {n*a:.3f} nm")
    label(.395, f"Repeat period   {2*w*a:.3f} nm")
    label(.30, "Ti displacement", 14, True)
    label(.245, f"↓  +{magnitude:g} pm along y    ↑  −{magnitude:g} pm along y", 11)
    label(.17, "Dots mark fixed Sr columns. O omitted.", 10)
    label(.13, "Arrow lengths enlarged for clarity.", 10)
    with plt.rc_context({"svg.fonttype": "none"}):
        for ext in ("png", "svg"):
            fig.savefig(prefix.with_suffix("." + ext), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain-cells", type=int, default=12, help="Cells per stripe, two stripes total")
    parser.add_argument("--cells-z", type=int, default=26)
    parser.add_argument("--shift-pm", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=Path("data/STO_polar/STO.extxyz"))
    args = parser.parse_args()
    atoms = build_supercell(args.domain_cells, args.cells_z, args.shift_pm)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, atoms, format="extxyz")
    field = column_map(atoms)
    np.save(args.output.with_name(args.output.stem + "_Ti_pm.npy"), field)
    preview(atoms, field, args.output)
    print(f"{args.output}: {len(atoms)} atoms, cell (nm) {atoms.cell.lengths() / 10}")


if __name__ == "__main__":
    main()
