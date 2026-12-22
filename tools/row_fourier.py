"""Row-wise Fourier vibration experiment. Run from repository root."""
from pathlib import Path
import numpy as np
import tifffile as tif
import torch
from scipy.ndimage import map_coordinates
from image_distortion_correction.displacement_models import _spline_coordinates

ROOT = Path("data/row_fourier")
DATA = {"EuAl4": ("EuAl4_example_1/PyImage_aligned.tif", 660, True),
        "CsV3Sb5": ("CsV3Sb5 LowRes/Stack.tif", 500, False)}


def row_basis(a, bins):
    h = a.shape[1]
    y = torch.arange(h, device=a.device)
    idx, weights = _spline_coordinates(y / (h-1), 12)
    spline = torch.linalg.qr(a.new_zeros(h, 12).scatter_(1, idx, weights))[0]
    k = a.new_tensor(bins)
    phase = 2 * torch.pi * k[:, None] * y.double() / h
    waves = torch.stack((phase.cos(), phase.sin()), 1).float() * (2/h)**.5
    if h % 2 == 0 and bins[-1] == h//2:
        waves[-1, 0] /= 2**.5
        waves[-1, 1] = 0
    basis = torch.cat((spline.T, waves.flatten(0, 1)))
    return basis


def fit(a, bins, strength):
    # Horizontal shifts preserve row power. Maximize coherent power across frames.
    n, h, w = a.shape
    a = a - a.mean((1, 2), keepdim=True)
    a = a / a.std((1, 2), keepdim=True)
    # Taper both ends, so the nonperiodic specimen edge has no wrap discontinuity.
    taper = a.new_ones(w)
    win = torch.hann_window(80, device=a.device)
    taper[:40], taper[-40:] = win[:40], win[40:]
    m = w // 8
    z = torch.fft.rfft(a * taper)[:, :, 1:m+1] / w
    omega = 2 * torch.pi * torch.arange(1, m+1, device=a.device) / w
    # Normalize by typical curvature so the shrinkage scale is comparable in pixels.
    curvature = (z.abs().square() * omega.square()).sum(-1).mean()
    basis = row_basis(a, bins)
    p = a.new_zeros(n, len(basis))
    q = p.clone()
    history = []
    # Accelerated proximal gradient with shared support across frames and phases.
    step = .12
    for i in range(400):
        dx = q @ basis
        shifted = z * torch.exp(1j * dx[..., None] * omega)
        mean = shifted.mean(0)
        grad = ((shifted * mean.conj()).imag * omega).sum(-1) / curvature
        v = q - step * (grad @ basis.T)
        v -= v.mean(0)
        groups = v[:, 12:].reshape(n, -1, 2)
        norm = torch.linalg.vector_norm(groups, dim=(0, 2))
        groups.mul_((1 - step * strength * (n*h)**.5 / norm.clamp_min(1e-12)).relu()[None,:,None])
        q = v + (i / (i+3)) * (v-p)
        p = v
        history.append(mean.abs().square().sum(-1).mean())
    amp = p[:, 12:].reshape(n, -1, 2).square().sum(2).mean(0).sqrt() / h**.5
    return (p @ basis).cpu().numpy(), amp.cpu().numpy(), torch.stack(history).cpu().numpy()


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
