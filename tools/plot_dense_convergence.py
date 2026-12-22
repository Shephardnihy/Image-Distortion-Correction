"""Summarize dense_convergence.py logs, treating each frame solve independently."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("data/dense_convergence")
scales = ["Quarter", "Half", "Full"]
colors = ["#146C94", "#B54D13", "#048065"]
rows = []
traces = []
for file in sorted(root.glob("*/history.jsonl"), reverse=True):
    name = file.parent.name
    records = [json.loads(line) for line in file.read_text().splitlines()]
    sizes = sorted({tuple(r["size"]) for r in records})
    for r in records:
        hist = r["history"]
        shared = r["operation"] == "shared"
        scale = "Shared" if shared else scales[sizes.index(tuple(r["size"]))]
        for i, reason in enumerate(hist["stop_reason"]):
            steps = np.array(hist["step"])
            n = int(np.count_nonzero(steps[:,i])) if steps.size else 0
            y = np.array(hist["objective"])[:,i]
            assert np.isfinite(y).all() and np.all(y[n:] == y[n])
            y = np.pad(y[:n+1], (0,500-n), mode="edge")
            gain = y[0] - y[-1]
            assert gain > 0 and np.all(np.diff(y) <= 1e-6)
            remaining = (y - y[-1]) / gain
            sustained = np.maximum.accumulate(remaining[::-1])[::-1]
            row = dict(dataset=name, stage=r["stage"], scale=scale,
                       frame="all" if shared else r["frame_indices"][i],
                       stop=reason, updates=n, initial=y[0], final=y[-1],
                       t95=np.argmax(sustained <= .05), t99=np.argmax(sustained <= .01),
                       t999=np.argmax(sustained <= .001))
            for k in (12,25,30,40,50,75,100,150,200,250,300,400):
                row[f"loss{k}"] = y[k]
                row[f"pct{k}"] = 100*(1-remaining[k])
            rows.append(row)
            traces.append((row, y, 100*remaining))

with (root/"summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

for name in dict.fromkeys(r["dataset"] for r in rows):
    print(name, "n | t95 t99 t999 updates %12 %30 %40 | p90 t99 updates | max updates")
    for scale in scales + ["All","Shared"]:
        for stage in (0,1,2,3):
            subset = [r for r in rows if r["dataset"]==name and
                      (r["scale"]==scale or scale=="All" and r["scale"]!="Shared")
                      and stage in (0,r["stage"])]
            if not subset or (scale in ("All","Shared") and stage): continue
            a = np.array([[r[k] for k in ("t95","t99","t999","updates","pct12","pct30","pct40")] for r in subset])
            print(scale, stage, len(a), np.median(a,axis=0).round(3),
                  np.percentile(a[:,[1,3]],90,axis=0).round(1), a[:,3].max())

for raw in (False, True):
    fig, axes = plt.subplots(2,3,figsize=(13,7), sharex=False, sharey=not raw)
    for j,name in enumerate(("EuAl4","CsV3Sb5")):
        for c, scale in enumerate(scales):
            ax = axes[j,c]
            ax.set_title(f"{name}   /   {scale} resolution", loc="left", weight="bold")
            for stage, color in enumerate(colors,1):
                curves = [t[1 if raw else 2] for t in traces if t[0]["dataset"]==name
                          and t[0]["scale"]==scale and t[0]["stage"]==stage]
                if not curves: continue
                lo,mid,hi = np.percentile(curves,[10,50,90],axis=0)
                x = np.arange(len(mid))
                if not raw:
                    lo,mid,hi = np.maximum([lo,mid,hi],.01)
                ax.fill_between(x,lo,hi,color=color,alpha=.10)
                ax.plot(x,mid,color=color,lw=2,label=f"Stage {stage}")
            ax.axvline(12,ls=":",color="#495466")
            if not raw:
                ax.set_yscale("log")
                ax.set_ylim(.01,130)
                ax.axhline(1,ls="--",color="#78838A",lw=1)
            ax.set_xlim(0, 80 if j == 0 else 250)
            ax.grid(alpha=.18)
            ax.spines[["right","top"]].set_visible(False)
            ax.set_xlabel("Accepted updates")
            if not c: ax.set_ylabel("Objective" if raw else "Loss reduction remaining (%)")
    fig.suptitle("Dense Berkels   /   " + ("Registration loss" if raw else "How much improvement remains?"),
                 x=.065, ha="left", fontsize=17, weight="bold")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.065,1,.95),w_pad=2,h_pad=2)
    fig.text(.065,.025,"Median and 10th–90th percentiles across frames. Dotted line at 12 updates. "
             + ("Final losses held after stopping." if raw else "Dashed line at 99% of observed gain. Values clipped at 0.01%."))
    fig.savefig(root/("objective.png" if raw else "convergence.png"),dpi=160)


