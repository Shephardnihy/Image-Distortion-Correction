"""Compare fit_model joint solvers on real stacks and seeded displacement injections."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve
import tifffile as tif
import torch

from image_distortion_correction.models import fit_model

MODELS = ("joint_local", "joint_spectral", "joint_jitter", "joint_lowrank")
FILES = {"EuAl4": "EuAl4_example_1/PyImage_aligned.tif", "CsV3Sb5": "CsV3Sb5 LowRes/Stack.tif"}
BINS = np.array([1, 8, 32, 64, 80, 96, 145, 200, 280, 360, 440, 495])
CASES = (*FILES, "tones", "zero", "noisy", "spatial", "large", "repeat")


@lru_cache(maxsize=1)
def synthetic(case):
    """Continuous texture observed at displaced coordinates. Truth uses inverse pull convention."""
    n, h, w = 12, 991, 224
    rng = np.random.default_rng(1811 if case == "repeat" else 937)
    y, x = np.indices((h, w), dtype=float)
    u, v = np.zeros((2, n, h, w), dtype='f')
    if case in ("tones", "noisy", "large", "repeat"):
        # Separate axes and opposing frame pairs give zero mean forward motion.
        bins = BINS if case != "large" else np.array([8])
        amp = {"tones": .08, "repeat": .08, "noisy": .05, "large": 5.}[case]
        for i in range(0, n, 2):
            phase = rng.uniform(0, 2*np.pi, (len(bins), 1))
            wave = amp*np.sin(2*np.pi*bins[:, None]*y[:, 0]/h + phase).sum(0)
            (u if i < n//2 else v)[i:i+2] = np.stack([wave, -wave])[:, :, None]
    if case == "spatial":
        for d in (u, v):
            a = gaussian_filter(rng.normal(size=(n//2,h,w)), (0, 16, 12))
            d[::2] = .4*a/a.std()
            d[1::2] = -d[::2]
    raw = np.zeros_like(u)
    # Evaluate an analytic, nonperiodically tiled specimen without resampling noise.
    for kx, ky, phase in zip(rng.uniform(-.095,.095,20), rng.uniform(-.095,.095,20),
                             rng.uniform(0,2*np.pi,20)):
        raw += np.cos(2*np.pi*(kx*(x+u)+ky*(y+v))+phase)
    raw /= raw.std()
    raw += rng.normal(0, .4 if case == "noisy" else .15, raw.shape)
    truth = np.zeros((n,2,h,w), dtype='f')
    for i in range(n):
        if case == "spatial":
            for _ in range(12):
                dx, dy = truth[i]
                coords = [y+dy, x+dx]
                for dest, src in zip(truth[i], (u[i],v[i])):
                    dest[:] = -map_coordinates(src, coords, order=1, mode="nearest")
        else:
            rows = np.arange(h)
            mapped = rows+v[i,:,0]
            assert np.diff(mapped).min() > 0
            truth[i,0] = -u[i]
            truth[i,1] = (np.interp(rows, mapped, rows)-rows)[:,None]
    return raw, truth


def score_synthetic(corrected, fields, truth, case):
    region = corrected[:, 10:-10, 10:-10]
    halves = [region[k::2].mean(0).ravel() for k in (0,1)]
    err = (fields-truth)[:,:,10:-10,10:-10]
    metrics = dict(correlation=np.corrcoef(halves)[0,1],
                   epe_rms=np.sqrt((err**2).sum(1).mean()))
    spectra = []
    if case in ("tones", "noisy", "large", "repeat"):
        for axis, sl in enumerate((slice(0,6),slice(6,12))):
            def coeff(d):
                return np.fft.rfft(d[sl,axis,:,10:-10].mean(-1),axis=-1)/d.shape[2]*2
            obs, ref = coeff(fields), coeff(truth)
            for k in BINS if case != "large" else [8]:
                z = obs[:,k]*ref[:,k].conj()
                gain = z.sum()/np.sum(abs(ref[:,k])**2)
                spectra.append(dict(axis="xy"[axis], bin=k, gain=abs(gain),
                                    phase_deg=np.angle(gain,deg=True),
                                    relative_error=np.linalg.norm(obs[:,k]-ref[:,k])/np.linalg.norm(ref[:,k]),
                                    truth_px=abs(ref[:,k]).mean()))
    return metrics, spectra


def real_scores(stack, case):
    """Score the original benchmark regions directly on the corrected stack."""
    if not np.isfinite(stack).all():
        raise ValueError("Nonfinite corrected stack")
    if case == "CsV3Sb5":
        assert stack.shape == (24, 1024, 1024)
        band = gaussian_filter(stack[:, 50:-50, 540:940], (0, 2, 2))
        assert band.min() > 0
        roi = stack[:, 80:944, 100:480]
        halves = [roi[k::2].mean(0) for k in (0, 1)]
        filtered = [(gaussian_filter(m, 3) - gaussian_filter(m, 20)).ravel() for m in halves]
        return np.corrcoef(filtered)[0, 1], np.sqrt(band.var(0).mean()), ""

    assert stack.shape == (29, 953, 981)
    roi = stack[:, 26:926, 40:940]
    assert roi.min() > 0
    # Recover displacement from the phases at the two EuAl4 Bragg peaks.
    peaks = np.array([[37, -35], [26, 64]]) / 900
    y, x = np.indices((900, 900))
    window = np.hanning(61).astype("f")
    kernel = np.outer(window, window)[None]
    phases = []
    for u, v in peaks:
        z = (roi - 31000) * np.exp(-2j*np.pi*(u*x + v*y)).astype("complex64")
        z = fftconvolve(z, kernel, mode="valid", axes=(1, 2))[:, ::15, ::15]
        phases.append(np.angle(z.mean(0) * z.conj()) / (2*np.pi))
    shifts = np.einsum("ij,jtyx->ityx", np.linalg.inv(peaks), phases)
    filtered = gaussian_filter(roi, (0, 1, 1)) - gaussian_filter(roi, (0, 10, 10))
    r = filtered.reshape(len(roi), -1)
    r -= r.mean(1, keepdims=True)
    other = r.sum(0) - r
    ncc = (r*other).sum(1) / (np.linalg.norm(r, axis=1)*np.linalg.norm(other, axis=1))
    return ncc.mean(), *shifts.std((1, 2, 3))


def run(case, key, device):
    if case in FILES:
        a = tif.imread(Path("data")/FILES[case]).astype("f")
    else:
        a, truth = synthetic(case)
    metrics = dict(case=case, model=key)
    if key == "input":
        corrected, fields = a, np.zeros((len(a),2,*a.shape[1:]),dtype="f")
    else:
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = perf_counter()
        result = fit_model(a, key, device=device, preset=case if case in FILES else "auto")
        if device == "cuda":
            torch.cuda.synchronize()
            metrics["peak_mib"] = torch.cuda.max_memory_allocated()/2**20
        metrics["seconds"] = perf_counter()-t
        corrected, fields = result.corrected, result.fields
    spectra = []
    if case in FILES:
        corr, other, dy = real_scores(corrected, case)
        metrics.update(correlation=corr, boundary_or_x=other, y=dy)
    else:
        info, spectra = score_synthetic(corrected, fields, truth, case)
        metrics.update(info)
    return [metrics], [dict(case=case,model=key,**r) for r in spectra]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--models", nargs="+", choices=("input",*MODELS), default=("input",*MODELS))
    p.add_argument("--out", type=Path, default=Path("data/lowrank"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.device == "cuda":
        print(torch.cuda.get_device_name(), torch.__version__, flush=True)
        fit_model(np.random.default_rng(1).normal(size=(2,192,128)), "joint_jitter",
                  device="cuda",steps=3,refine_steps=1)
    for case in args.cases:
        for key in args.models:
            print(case,key,flush=True)
            for label, rows in zip(("scores","frequency"),run(case,key,args.device)):
                if not rows:
                    continue
                with (args.out/f"{case}_{key}_{label}.csv").open("w",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                print(rows[0],flush=True)


if __name__ == "__main__":
    main()
