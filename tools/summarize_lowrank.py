"""Summarize benchmark_lowrank.py CSVs, with explicit frequency error thresholds."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from benchmark_lowrank import BINS, CASES, FILES, MODELS


def summarize(source=Path("data/lowrank"), dest=Path("docs/benchmark")):
    dest.mkdir(exist_ok=True, parents=True)
    by_key = {}
    for kind in ("scores", "frequency"):
        records = []
        for case in CASES:
            for model in ("input", *MODELS):
                if kind == "frequency" and case not in ("tones", "repeat", "noisy", "large"):
                    continue
                with (source/f"{case}_{model}_{kind}.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                if kind == "scores" and case not in FILES:
                    # Pilot runs shared the GPU during some synthetic tests.
                    rows[0].pop("seconds", None)
                    rows[0].pop("peak_mib", None)
                if kind == "frequency":
                    for axis in "xy":
                        subset = [r for r in rows if r["axis"] == axis]
                        by_key[case,model,axis] = subset
                records.extend(rows)
        with (dest/f"lowrank_{kind}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True)
    labels = ["Local", "Spectral", "Wavelet", "Low rank"]
    for ax, axis in zip(axes, "xy"):
        ax.set_title(f"{axis.upper()} displacement", loc="left", fontweight="bold")
        for key, label, color, marker in zip(MODELS, labels,
                ["#6b7280", "#c45918", "#7154b1", "#007a76"], ["s", "o", "^", "D"]):
            def series(case, metric):
                return np.array([float(r[metric]) for r in by_key[case,key,axis]])
            gains = [series(c,"gain") for c in ("tones","repeat")]
            ax.plot(BINS, np.mean(gains,axis=0), color=color, label=label, marker=marker, ms=4, lw=2)
            ax.fill_between(BINS, *gains, color=color, alpha=.12)
            for cases in (("tones","repeat"), ("noisy",)):
                err = np.max([series(c,"relative_error") for c in cases],axis=0)
                cutoffs = [max([0,*BINS[np.maximum.accumulate(err)<=bound]]) for bound in (.25,.5)]
                print(key, axis, cases, *cutoffs, "last gain", round(series(cases[-1],"gain")[-1],3))
        ax.set(xlim=(-5,505), ylim=(-.03,1.15), xlabel="Cycles per frame",
               xticks=[1,80,145,200,280,360,440,495])
        ax.axhline(1, color="#888888", ls="--", lw=.8)
        ax.grid(axis="y",alpha=.18)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Recovered amplitude / true amplitude")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0,0,1,.91))
    fig.savefig(dest/"lowrank_response.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    summarize()
