"""Score measured-frame corrections using guarded strips and full-fit metrics."""
import csv
import numpy as np
import tifffile as tif
from joint_jitter import ROOT, DATA
from train_jitter_base import STRIPS
from residual_study import validate
from score_pyramid import stats
from pathlib import Path


def report(root):
    rows = []
    for split in ("validation", "full"):
        for morph, (name, folder, _) in enumerate(DATA):
            for stage in ("base", "control", "frozen", "joint", "frozen_sparse", "joint_sparse"):
                dest = root/split/name/stage
                if stage == "base":
                    dest = Path("data")/folder/("jitter_base" if split=="validation" else "basis_more")
                path = dest/"corrected.tif"
                a = tif.imread(path)
                assert np.isfinite(a).all()
                row = dict(split=split, dataset=name, stage=stage)
                if split == "validation":
                    # A 22-pixel margin covers lateral shift plus interpolation support.
                    with np.load(dest/"fields.npz") as z:
                        if stage == "base":
                            dx = sum(z[k] for k in ("rigid","slow","fast"))[0]
                            profile = np.load(dest/"edge.npz")["profile"]
                        else:
                            dx, profile = z["field"][0], z["profile"]
                        assert abs(dx).max() + abs(profile).max() + 1 < 22
                    regions = [(lo+8, hi-8) for lo,hi in STRIPS]
                    row.update(zip(("strip118","strip328","strip698"),validate(a,regions)))
                else:
                    _, metrics = stats(path, morph)
                    row.update(zip(("correlation","boundary_or_x","y"),metrics))
                if stage != "base":
                    with np.load(dest/"fields.npz") as z:
                        u = z["jitter"]
                        assert np.max(abs(u.mean(1))) < 1e-5
                        row.update(rms=np.sqrt((u*u).sum(0).mean()), peak=np.linalg.norm(u,axis=0).max(),
                                   active=np.any(z["coefficients"],axis=0).mean(),
                                   spacing=min(1+np.diff(z["field"][1]).min(),1+np.diff(z["profile"]).min()))
                        assert row["spacing"] > 0
                print(name,stage,*[round(float(v),7) for v in list(row.values())[3:] if v!=""],flush=True)
                rows.append(row)
    with (root/"scores.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    report(ROOT)

