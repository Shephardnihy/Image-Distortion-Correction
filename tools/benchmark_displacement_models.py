"""Compare dense and per-stack models on known raster distortion or cached STEM scans."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from image_distortion_correction import DisplacementConfig, JointRegistration, OptimizerConfig, RegistrationConfig
from image_distortion_correction.displacement_models import FIELD_MODELS
from image_distortion_correction.losses import registration_loss


def synthetic() -> tuple[Tensor, Tensor]:
    h, w = 64, 80
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")

    def specimen(x: Tensor) -> Tensor:
        return (
            (0.43 * x + 0.16 * y).sin() + 0.72 * (0.21 * x - 0.49 * y).cos()
            + 0.37 * (0.11 * x + 0.34 * y).sin() + 0.33 * (0.87 * x + 0.04 * y).cos()
        )

    shift = 1.2 + 0.65 * (y * (4 * torch.pi / (h - 1))).sin()
    shear = 0.023 * (y * (2 * torch.pi / (h - 1))).cos()
    center = (w - 1) / 2
    moved = specimen((x - shift + shear * center) / (1 + shear))
    frames = torch.stack((specimen(x), moved))[:, None]
    dx = shift + shear * (x - center)
    return frames, torch.stack((dx, torch.zeros_like(dx)))[None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Optional NPZ containing frames and registration_frames.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=40, help="Optimizer iteration cap per level.")
    parser.add_argument("--models", nargs="+", choices=FIELD_MODELS, default=list(FIELD_MODELS))
    parser.add_argument("--regularization", type=float, default=20.0)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.inputs is None:
        frames, expected = synthetic()
        source = frames
    else:
        with np.load(args.inputs, allow_pickle=False) as archive:
            frames = torch.from_numpy(np.asarray(archive["frames"], dtype=np.float32)[:, None])
            source = torch.from_numpy(np.asarray(archive["registration_frames"], dtype=np.float32)[:, None])
        expected = None
    source = source.to(args.device)
    shape = source.shape[-2:]
    levels = tuple(dict.fromkeys((tuple(max(2, dim // 2) for dim in shape), shape)))
    target, moving = source[:1], source[1:]
    zero = source.new_zeros((len(moving), 2, *shape))

    def scores(field: Tensor) -> tuple[float, float]:
        loss = registration_loss(target, moving, field, 0)
        return float(-loss.similarity.mean()), float(loss.overlap.mean())

    initial_ncc, _ = scores(zero)
    for model in args.models:
        config = RegistrationConfig(
            displacement=DisplacementConfig(model=model), levels=levels,
            extra_stages=0, accumulate=False, reduce_deformations=False,
            optimizer=OptimizerConfig(iterations=args.iterations), regularization=args.regularization,
        )
        result = JointRegistration(config, device=args.device).fit(frames, registration_images=source)
        fitted = result.displacements[1:]
        ncc, overlap = scores(fitted)
        row = {
            "model": model, "initial_ncc": initial_ncc, "fitted_ncc": ncc,
            "overlap": overlap, "parameters_per_frame": result.diagnostics[-1].parameters_per_frame,
            "seconds": result.elapsed_seconds, "peak_gpu_bytes": result.peak_gpu_bytes,
        }
        if expected is not None:
            row["initial_endpoint_error_px"] = float(expected.norm(dim=1).mean())
            row["endpoint_error_px"] = float((fitted - expected.to(fitted)).norm(dim=1).mean())
        print(json.dumps(row), flush=True)
        del result, fitted


if __name__ == "__main__":
    main()
