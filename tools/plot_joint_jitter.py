"""Plot validation gains and the wavelet term from the full-data joint fits."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    with (root/"scores.csv").open() as f:
        scores = {(r["dataset"], r["stage"]): r for r in csv.DictReader(f)
                  if r["split"] == "validation"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), layout="constrained")
    fig.suptitle("Joint neural registration with db4 jitter", fontsize=16)
    for (ax, bx), name in zip(axes, ("EuAl4", "CsV3Sb5")):
        def values(stage):
            row = scores[name, stage]
            return np.array([float(row[k]) for k in ("strip118", "strip328", "strip698")])
        control = values("control")
        for j, (stage, label, color) in enumerate([
                ("frozen", "Frozen", "#95b4c4"), ("joint", "Joint", "#007a78"),
                ("joint_sparse", "Joint, stronger penalty", "#b15a27")]):
            ax.bar(np.arange(3)+(j-1)*.24, 100*(1-values(stage)/control),
                   width=.23, label=label, color=color)
        ax.axhline(0, color="#444444", lw=.7)
        ax.set_xticks(range(3), ["118–141", "328–351", "698–721"])
        ax.set(title=name+"   |   Held-out fluctuation reduction", xlabel="Columns",
               ylabel="Change vs. neural control (%)")
        if name == "EuAl4":
            ax.legend(fontsize=8, loc="upper left")
        with np.load(root/"full"/name/"joint"/"fields.npz") as z:
            mag = np.linalg.norm(z["jitter"], axis=0)
        im = bx.imshow(mag, cmap="magma", aspect="auto", interpolation="nearest",
                       extent=(0, mag.shape[1], len(mag)+.5, .5))
        bx.set(title="Joint fit   |   Wavelet displacement magnitude", xlabel="Scan row", ylabel="Frame")
        fig.colorbar(im, ax=bx, label="Pixels")
    fig.savefig(root/"comparison.png", dpi=145)


if __name__ == "__main__":
    plot(Path("data/joint_jitter"))
