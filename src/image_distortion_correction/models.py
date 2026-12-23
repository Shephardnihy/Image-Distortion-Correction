"""Selectable non-4D stack models for notebooks. Requires the notebooks dependency group."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

from .displacement_models import DisplacementConfig, FIELD_MODELS
from .jitter import JitterSpecimen, db4_details
from .lowrank import fit_lowrank
from .optimization import OptimizerConfig
from .registration import JointRegistration, RegistrationConfig
from .residuals import variants, warp
from .row_fits import fit_shared, fit_smooth, fit_x, fit_xy
from .specimen_fit import refine, train_base

ALL_MODEL_METHODS = {
    "Berkels": "dense",
    "Rigid line": "rigid_line",
    "Affine line": "affine_line",
    "Temporal B-spline": "temporal_bspline",
    "Temporal Fourier": "temporal_fourier",
    "SIREN": "temporal_siren",
    "Spatial IDIR": "spatial_idir",
    "Temporal Gaussian": "temporal_gaussian",
    "Spatial Gaussian": "spatial_gaussian",
    "Fourier + line": "hybrid",
    "Shared INR X": "shared_x",
    "Shared INR XY": "shared_xy",
    "Smooth constant": "smooth_constant",
    "Smooth linear": "smooth_linear",
    "Smooth cubic": "smooth_cubic",
    "Row Fourier X": "row_fourier",
    "Row Fourier XY": "row_fourier_xy",
    "Linear drift + Fourier": "row_fourier_linear",
    "Linear drift + Fourier + db4": "row_fourier_db4",
    "Joint + low rank": "joint_lowrank",
    "Joint specimen": "joint_specimen",
    "Joint + profile": "joint_profile",
    "Joint + patch": "joint_patch",
    "Joint pyramid": "joint_pyramid",
    "Joint expanded": "joint_expanded",
    "Joint wide band": "joint_band_wide",
    "Joint expanded wide band": "joint_basis_wide",
    "Joint + 145 cycles": "joint_target145",
    "Joint + spectral": "joint_spectral",
    "Joint + temporal": "joint_temporal",
    "Joint + local": "joint_local",
    "Joint + extra updates": "joint_control",
    "Frozen + Wavelet": "joint_frozen",
    "Frozen + sparse Wavelet": "joint_frozen_sparse",
    "Joint + Wavelet": "joint_jitter",
    "Joint + sparse Wavelet": "joint_jitter_sparse",
}


# Shortlist based on docs/project-summary.md and docs/joint-jitter.md.
MODEL_METHODS = {
    name: ALL_MODEL_METHODS[name]
    for name in (
        "Berkels", "SIREN", "Row Fourier XY",
        "Joint + local", "Joint + spectral", "Joint + Wavelet", "Joint + low rank",
    )
}


@dataclass
class StackFit:
    corrected: np.ndarray
    fields: np.ndarray
    curves: dict[str, np.ndarray]
    seconds: float


def _standard(a, key, device, iterations):
    config = RegistrationConfig(
        displacement=DisplacementConfig(model=key),
        initial_reference="mean", accumulate=False, reduce_deformations=True,
        extra_stages=2, batch_size=2, optimizer=OptimizerConfig(iterations=iterations),
    )
    fit = JointRegistration(config, device=device).fit(torch.from_numpy(a)[:, None], return_aligned=True)
    stages = {}
    for d in fit.diagnostics:
        if d.operation == "direct" and d.size == a.shape[1:]:
            stages.setdefault(d.stage, []).extend(np.asarray(d.history.objective).T)
    curves = {}
    for stage, traces in stages.items():
        length = max(map(len, traces))
        curves[f"Stage {stage} median loss"] = np.median(
            [np.pad(t, (0, length-len(t)), mode="edge") for t in traces], axis=0)
    return fit.aligned_frames[:, 0].cpu().numpy(), fit.displacements.cpu().numpy(), curves


def _rows(a, key, device, steps):
    n, h, w = a.shape
    label = "Loss"
    if key.startswith("smooth_"):
        modes = {"smooth_constant": 1, "smooth_linear": 2, "smooth_cubic": 4}
        d, history = fit_smooth(a, modes[key], device, steps or 400)
    elif key.startswith("shared_"):
        d, history = fit_shared(torch.as_tensor(a, device=device), key == "shared_xy", steps or 600)
    else:
        bins = list(range(1, h//2+1))
        if key == "row_fourier":
            label = "Coherent power (higher is better)"
            dx, _, history = fit_x(torch.as_tensor(a, device=device), bins, .003, steps or 400)
            d = np.stack((dx, np.zeros_like(dx)), axis=1)
        else:
            label = "Mean squared error"
            train = torch.as_tensor(gaussian_filter(a, (0, 1.2, 1.2)), device=device)
            if key == "row_fourier_xy":
                d, _, history = fit_xy(train, bins, .003, steps=steps or 450)
            else:
                drift = train.new_tensor(np.linalg.qr(np.c_[np.ones(h), np.arange(h)])[0].T)
                details = db4_details(h, 5)[0].to(train) if key == "row_fourier_db4" else None
                p, basis, history = fit_xy(train, bins, .003, steps=steps or 450,
                                           drift=drift, details=details, wave_strength=.10)
                shifts = p @ basis
                d = (shifts - shifts.mean(0)).cpu().numpy()
                history = history.cpu().numpy()
    if d.ndim == 3:
        d = np.broadcast_to(d[..., None], (n, 2, h, w))
    fourier = key.startswith("row_fourier")
    # Preserve subpixel offsets at the border when adding integer coordinates.
    y, x = np.indices((h, w), dtype=np.float64)
    corrected = np.empty_like(a)
    for i, (dx, dy) in enumerate(d):
        corrected[i] = map_coordinates(a[i], [y+dy, x+dx], order=3 if fourier else 1,
                                       mode="nearest" if fourier else "constant")
    return corrected, d, {label: history}


def _joint(a, key, device, preset, steps, refine_steps):
    n, h, w = a.shape
    morph = preset == "CsV3Sb5"
    center, scale = {"EuAl4": (31000, 2500), "CsV3Sb5": (24000, 8000),
                     "auto": (a.mean(), a.std())}[preset]
    edge = key != "joint_specimen"
    study = {"joint_patch": "patch_full", "joint_pyramid": "pyramid"}.get(key)
    motion = None
    if key not in ("joint_specimen", "joint_profile", "joint_patch", "joint_pyramid"):
        motion = dict(ranks=(12, 16) if key == "joint_band_wide" else (15, 32),
                      ceiling=480 if key.endswith("_wide") else 160)
    net, params, loss = train_base(
        a, np.arange(w), center, scale, device=device, edge=edge, morphology=morph,
        steps=steps or (1800 if morph or not edge else 1200), motion_options=motion, study=study)
    curves = {"Specimen loss": loss}
    if key.startswith(("joint_jitter", "joint_frozen")) or key == "joint_control":
        model = JitterSpecimen(n, h, w).to(device)
        model.net = net
        model.shape, model.amplitude, model.modes = params
        data = torch.as_tensor((a-center)/scale, device=device)
        penalty = (.001 if morph else .06) * (3 if key.endswith("_sparse") else 1)
        stages = ["control"] if key == "joint_control" else ["frozen"]
        if key.startswith("joint_jitter"):
            stages.append("joint")
        for stage in stages:
            curves[f"{stage} MSE"] = refine(model, data, torch.arange(w, device=device),
                                             morph, stage, penalty, steps=refine_steps)
        with torch.no_grad():
            field, profile = (v.cpu().numpy() for v in model.fields())
    else:
        with torch.no_grad():
            field = sum(net.components()).cpu().numpy()
            profile = np.zeros((n, w), dtype="f")
            if edge:
                shape, amplitude, modes = params
                profile = ((amplitude-amplitude.mean())[:, None] * (modes @ shape)).cpu().numpy()
    if not (np.all(np.diff(field[1]) > -1) and np.all(np.diff(profile) > -1)):
        raise ValueError("Cannot invert a non-monotone specimen map")
    offsets = np.empty((n, 2, h, w), dtype="f")
    residual = np.zeros_like(field)
    weights = None
    variant = key.removeprefix("joint_")
    if variant in ("local", "spectral", "temporal", "target145"):
        base, _ = warp(a, field, profile, residual, weights)
        smooth = gaussian_filter(base, (0, 1.6, 1.6))
        smooth[:, :30] = smooth[:, 30:31]
        smooth[:, -30:] = smooth[:, -31:-30]
        x = np.arange(w)
        residual, weights = next((d, b) for name, d, b in variants(smooth, (x>45) & (x<w-45))
                                 if name == variant)
    corrected, _ = warp(a, field, profile, residual, weights, offsets=offsets)
    return corrected, offsets, curves


def fit_model(stack, model, *, device=None, preset="auto", iterations=12, steps=None, refine_steps=180,
              rank=32):
    """Fit one MODEL_METHODS value to [N,H,W]. Fields are [N,2,H,W] pull offsets in pixels.

    iterations controls the multiscale solver. steps overrides the row or specimen
    training schedule. refine_steps applies separately to each jitter stage.
    rank caps the per-frame, per-component factorization for joint_lowrank
    before frame centering. Its default schedule uses 1500 steps.
    """
    if model not in ALL_MODEL_METHODS.values():
        raise ValueError(f"Unknown model {model!r}. Select a value from MODEL_METHODS.")
    if preset not in ("auto", "EuAl4", "CsV3Sb5"):
        raise ValueError("Choose auto, EuAl4 or CsV3Sb5.")
    if min(iterations, refine_steps, steps if steps is not None else 1) < 1:
        raise ValueError("Step counts must be positive.")
    a = np.ascontiguousarray(stack, dtype=np.float32)
    if a.ndim != 3 or len(a) < 2 or not np.isfinite(a).all() or np.any(a.std((1,2)) == 0):
        raise ValueError("Expected at least two finite, nonconstant grayscale frames [N,H,W].")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    start = perf_counter()
    if model in FIELD_MODELS:
        result = _standard(a, model, device, iterations)
    else:
        rows = 481 if model.endswith("_wide") else 161
        if model.startswith("row_fourier"):
            rows = 218 if model == "row_fourier_db4" else 12
        if a.shape[1] < rows or a.shape[2] < 96:
            raise ValueError(f"{model} needs at least {rows} rows and 96 columns.")
        with torch.random.fork_rng():
            if model == "joint_lowrank":
                result = fit_lowrank(a, device, preset, steps or 1500, rank)
            elif model.startswith("joint_"):
                result = _joint(a, model, device, preset, steps, refine_steps)
            else:
                result = _rows(a, model, device, steps)
    if not all(np.isfinite(v).all() for v in (*result[:2], *result[2].values())):
        raise ValueError(f"{model} produced non-finite results.")
    return StackFit(*result, perf_counter()-start)
