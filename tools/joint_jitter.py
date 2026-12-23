"""Run after train_jitter_base.py (validation) or run_capacity.py (full)."""
import argparse
import copy
from pathlib import Path

import numpy as np
import tifffile as tif
import torch

from image_distortion_correction.jitter import JitterSpecimen
from image_distortion_correction.specimen_fit import refine
from eual4_joint import correct
from train_jitter_base import columns

ROOT = Path("data/joint_jitter")
DATA = [("EuAl4", "EuAl4_example_1", "PyImage_aligned.tif"),
        ("CsV3Sb5", "CsV3Sb5 LowRes", "Stack.tif")]


def load_base(src, size, device):
    model = JitterSpecimen(*size).to(device)
    model.net.load_state_dict(torch.load(src/"model.pt", weights_only=True, map_location=device))
    with np.load(src/"edge.npz") as edge, np.load(src/"fields.npz") as parts, torch.no_grad():
        for key in ("amplitude", "shape"):
            getattr(model, key).copy_(torch.from_numpy(edge[key]))
        field, profile = model.fields()
        np.testing.assert_allclose(profile.cpu(), edge["profile"], atol=2e-5)
        np.testing.assert_allclose(field.cpu(), sum(parts[k] for k in ("rigid","slow","fast")), atol=2e-4)
    return model


@torch.no_grad()
def save(model, a, dest, history, penalty):
    dest.mkdir(parents=True, exist_ok=True)
    field, profile = [v.cpu().numpy() for v in model.fields()]
    wave = model.jitter().cpu().numpy()
    coeff = model.jitter.coeff.cpu().numpy()
    spacing = min(1+np.diff(field[1]).min(), 1+np.diff(profile).min())
    if not np.isfinite(field).all() or not np.isfinite(profile).all() or spacing <= 0:
        raise ValueError("Invalid deformation")
    print(dest, "min spacing", spacing, "peak jitter", np.linalg.norm(wave, axis=0).max(),
          "active", np.any(coeff, axis=0).sum(), flush=True)
    corrected = correct(a, field, profile)
    tif.imwrite(dest/"corrected.tif", corrected, photometric="minisblack")
    tif.imwrite(dest/"mean.tif", (corrected.sum(0)/np.maximum((corrected>0).sum(0),1)).astype("f"))
    torch.save(model.state_dict(), dest/"model.pt")
    np.savez_compressed(dest/"fields.npz", field=field, profile=profile, jitter=wave,
                        coefficients=coeff, counts=model.jitter.counts, mse=history, penalty=penalty)


def run(morph, full, device, sparse=False):
    name, folder, file = DATA[morph]
    src = Path("data")/folder
    a = tif.imread(src/file).astype("f")
    base = load_base(src/("basis_more" if full else "jitter_base"), a.shape, device)
    out = ROOT/("full" if full else "validation")/name
    center, scale = (24000,8000) if morph else (31000,2500)
    data = torch.tensor((a-center)/scale, device=device)
    cols = torch.as_tensor(np.arange(a.shape[-1]) if full else columns(a.shape[-1]), device=device)
    penalty = .001 if morph else .06
    if sparse:
        penalty = .003 if morph else .18
    for stage in (("frozen", "joint") if sparse else ("frozen", "joint", "control")):
        if stage != "joint":
            model = copy.deepcopy(base)
        history = refine(model, data, cols, morph, stage, penalty)
        save(model, a, out/(stage+"_sparse" if sparse else stage), history, penalty if stage != "control" else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--sparse", action="store_true")
    args = parser.parse_args()
    for morph in (False, True):
        run(morph, args.full, args.device, args.sparse)
