"""Compare the saved db4 fits with previous X/Y results on the same pixels."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
from row_fourier_db4 import OUT, ROOT, DATA
from score_row_fourier import scores


def report():
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    labels = ["Previous spline", "Linear drift", "+ db4  0.04", "+ db4  0.10", "+ db4  0.25"]
    models = ["light", "linear", "db4_0.04", "db4_0.10", "db4_0.25"]
    rows = []
    for i, (name, (_, _, left)) in enumerate(DATA.items()):
        for model in models:
            root = ROOT/"xy" if model == "light" else OUT
            with (root/"scores.csv").open() as f:
                row = next(r for r in csv.DictReader(f) if r["dataset"]==name and r["model"]==model)
            stack = tif.imread(root/name/(model+".tif"))
            half, pair = scores(stack, left)
            np.testing.assert_allclose([half, pair], [float(row[k]) for k in ("split_half","mean_pair")])
            with np.load(root/name/(model+".npz")) as d:
                assert (1+np.diff(d["dy"],axis=1)).min() > 0
                if model != "light":
                    total = d["drift"]+d["fourier"]+d["wavelet"]
                    np.testing.assert_allclose(total, np.stack([d["dx"],d["dy"]],axis=1))
                    assert abs(total.mean(0)).max() < 1e-5
                if model == "db4_0.10":
                    magnitude = np.linalg.norm(d["wavelet"],axis=1)
                    print(name, magnitude.shape, "RMS, max",np.mean(magnitude**2)**.5,magnitude.max())
            rows.append(dict(dataset=name,model=model,split_half=half,mean_pair=pair,
                             frequencies=row.get("frequencies",row.get("active")),
                             wave_groups=row.get("wave_groups",0)))
        ax, bx = axes[i]
        s = np.array([r["split_half"] for r in rows[-5:]])
        ax.axvline(s[0],ls="--",color="0.65")
        ax.scatter(s,range(5),c=["#334155","#334155","#007e7b","#007e7b","#007e7b"],s=50)
        ax.set_yticks(range(5),labels)
        ax.set_ylim(4.6,-.6)
        ax.set_xlim(s.min()-.12*np.ptp(s),s.max()+.52*np.ptp(s))
        ax.set_xticks([])
        for j,v in enumerate(s):
            ax.annotate(f"{v:.6f}",(v,j),xytext=(9,-4),textcoords="offset points")
        ax.set_title(name+"   |   Held-out split-half correlation",loc="left")
        im = bx.imshow(magnitude,aspect="auto",interpolation="nearest",cmap="magma",
                       extent=(0,magnitude.shape[1],len(magnitude)+.5,.5))
        bx.set(title="Wavelet displacement at penalty 0.10",xlabel="Scan row",ylabel="Frame")
        fig.colorbar(im,ax=bx,label="Pixels")
    fig.savefig(OUT/"comparison.png",dpi=140)
    with (OUT/"comparison.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    report()

