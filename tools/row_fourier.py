"""Row-wise Fourier vibration experiment. Run from repository root."""
from pathlib import Path
import numpy as np
import tifffile as tif
import torch
from scipy.ndimage import map_coordinates

from image_distortion_correction.row_fits import fit_x as fit, row_basis
ROOT = Path("data/row_fourier")
DATA = {"EuAl4": ("EuAl4_example_1/PyImage_aligned.tif", 660, True),
        "CsV3Sb5": ("CsV3Sb5 LowRes/Stack.tif", 500, False)}


def run(name, file, cut, left):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    a = tif.imread(Path("data") / file).astype("f")
    n, h, w = a.shape
    train = torch.tensor(a[:, :, 20:cut] if left else a[:, :, cut:-20], device="cuda")
    full = list(range(1, h//2+1))
    y, x = np.indices((h,w))
    for label, bins, strength in [("four", [1,2,4,8], 0), ("full", full, 0),
                                  ("sparse", full, .01), ("light", full, .003)]:
        dx, amp, history = fit(train, bins, strength)
        print(name, label, np.max(abs(dx)), (amp>0).sum(), history[::99],
              np.array(bins)[amp.argsort()[::-1][:8]], flush=True)
        assert np.isfinite(dx).all()
        np.savez(out / (label+".npz"), dx=dx, rms=amp, bins=bins, power=history, strength=strength)
        corrected = np.stack([map_coordinates(f, [y, x+d[:,None]], order=3, mode="nearest")
                              for f,d in zip(a,dx)])
        tif.imwrite(out / (label+".tif"), corrected, photometric="minisblack")


if __name__ == "__main__":
    for name, args in DATA.items():
        run(name, *args)
