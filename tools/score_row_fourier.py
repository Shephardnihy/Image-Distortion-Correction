"""Score held-out columns and plot fitted horizontal frequency amplitudes."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
from scipy.ndimage import gaussian_filter
from row_fourier import DATA, ROOT


def scores(a, left):
    region = a[:, 80:-80, 700:940] if left else a[:, 80:-80, 100:460]
    small, large = (1, 5) if left else (3, 20)
    band = gaussian_filter(region, (0,small,small)) - gaussian_filter(region, (0,large,large))
    halves = [band[i::2].mean(0).ravel() for i in (0,1)]
    x = band.reshape(len(a), -1)
    corr = np.corrcoef(x)
    return np.corrcoef(halves)[0,1], corr[np.triu_indices(len(a),1)].mean()


def report(root):
    rows = []
    fig, axes = plt.subplots(2,2,figsize=(12,6),layout="constrained")
    preview, panels = plt.subplots(2,4,figsize=(12,6),layout="constrained")
    for j,(name,(file,cut,left)) in enumerate(DATA.items()):
        folder = root/name
        for label in ("input","four","full","light","sparse"):
            a = tif.imread("data/"+file if label=="input" else folder/(label+".tif")).astype("f")
            assert np.isfinite(a).all()
            half, pair = scores(a, left)
            if label != "full":
                col = ["input","four","light","sparse"].index(label)
                ax = panels[j,col]
                mean = a.mean(0)
                crop = mean[310:530,710:930] if left else gaussian_filter(mean,2)[360:680,120:440]
                if col == 0:
                    lo, hi = np.percentile(crop,[.3,99.7])
                    margin = .25*(hi-lo)
                ax.imshow(crop,cmap="gray",vmin=lo-margin,vmax=hi+margin)
                ax.set_title(name+"  /  "+label)
                ax.axis("off")
            active, peaks = 0, ""
            if label != "input":
                with np.load(folder/(label+".npz")) as d:
                    assert abs(d["dx"]).max() < 39
                    amp, k = d["rms"], d["bins"]
                    active = int((amp>0).sum())
                    peaks = " ".join(map(str,k[amp.argsort()[::-1][:6]]))
                    if label in ("full","sparse"):
                        axes[j,0].plot(k,amp,lw=1,label=label)
            row = dict(dataset=name,model=label,active=active,split_half=half,mean_pair=pair,peaks=peaks)
            print(row,flush=True)
            rows.append(row)
        ax,bx = axes[j]
        ax.set(xlabel="Cycles per frame",ylabel="RMS shift (px)",title=name+"   |   Fourier amplitudes",xscale="log")
        ax.legend()
        bx.barh([r["model"] for r in rows[-5:]], [r["split_half"] for r in rows[-5:]],color="#196d82")
        bx.bar_label(bx.containers[0],fmt="%.4f",padding=4)
        bx.set(title="Held-out split-half correlation",xlim=(0,1.14))
    preview.savefig(root/"held_out_means.png",dpi=150)
    fig.savefig(root/"comparison.png",dpi=150)
    with (root/"scores.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    report(ROOT)
    report(ROOT/"xy")
