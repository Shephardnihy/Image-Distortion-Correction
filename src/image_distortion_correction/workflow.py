"""Run and persist the registration against an exported pyMatchSeries calculation."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from .optimization import OptimizerConfig
from .progress import TerminalProgress
from .reference import cache_inputs, read_parameters, save_npz, sha256
from .registration import JointRegistration, RegistrationConfig, StageResult


def config_from_parameters(path: Path) -> RegistrationConfig:
    """Map the supported bench settings into the same PyTorch solver."""
    settings = read_parameters(path)
    unsupported = [
        name for name in ("useCorrelationToInitTranslation", "resizeInput", "skipStage1", "calcInverseDeformation")
        if settings.get(name)
    ]
    if unsupported:
        raise ValueError(f"Unsupported pyMatchSeries options: {', '.join(unsupported)}")
    precision = settings["precisionLevel"]
    stop = settings["stopLevel"]
    refine_stop = settings["refineStopLevel"]
    if stop != precision or refine_stop != precision:
        raise ValueError("The benchmark requires registration through the image resolution.")
    if not settings["resampleInsteadOfProlongateDeformation"]:
        raise ValueError("The benchmark requires bilinear transfer of offsets across grids.")
    levels = tuple((2**level,) * 2 for level in range(settings["startLevel"], stop + 1))
    refine = tuple((2**level,) * 2 for level in range(settings["refineStartLevel"], refine_stop + 1))
    return RegistrationConfig(
        regularization=float(settings["lambda"]),
        level_lambda_factor=float(settings["lambdaFactor"]),
        extra_stages=int(settings["numExtraStages"]),
        extra_stages_lambda_factor=float(settings["extraStagesLambdaFactor"]),
        levels=levels,
        refine_levels=refine,
        accumulate=not settings["dontAccumulateDeformation"],
        reuse_adjacent=bool(settings["reuseStage1Results"]),
        median_target=bool(settings["useMedianAsNewTarget"]),
        reduce_deformations=bool(settings["reduceDeformations"]),
        normalize=not settings["dontNormalizeInputImages"],
        normalize_min_to_zero=bool(settings["normalizeMinToZero"]),
        saturation_percent=settings.get("enhanceContrastSaturationPercentage"),
        pre_smooth_sigma=float(settings["preSmoothSigma"]),
        discretization="quocmesh",
        optimizer=OptimizerConfig(
            iterations=int(settings["maxGDIterations"]),
            gradient_tolerance=float(settings["stopEpsilon"]),
        ),
    )


def tensor_from_frames(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(array, dtype=np.float32)[:, None])


def run_gpu(
    inputs: Path,
    calculation: Path,
    output: Path,
    *,
    batch_size: int = 4,
    iterations: int | None = None,
    device: str = "cuda",
    force: bool = False,
    weak_gradient: bool = False,
    reference_schedule: bool = False,
    progress: str = "auto",
) -> dict:
    """Save stage checkpoints, final Float32 arrays, and diagnostics."""
    if output.exists() and not force:
        raise FileExistsError(f"GPU output already exists: {output}")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("The requested CUDA device is unavailable in this environment.")
    parameters = calculation / "config.par"
    parameters_hash = sha256(parameters)
    config = replace(
        config_from_parameters(parameters), batch_size=batch_size, quocmesh_weak_gradient=weak_gradient,
    )
    config = replace(config, optimizer=replace(
        config.optimizer,
        iterations=iterations if iterations is not None else config.optimizer.iterations,
        reference_schedule=reference_schedule,
        line_search_trials=42 if reference_schedule else config.optimizer.line_search_trials,
    ))

    with np.load(inputs, allow_pickle=False) as archive:
        if archive["parameters_sha256"].item() != parameters_hash:
            raise ValueError("Input cache and calculation parameters come from different runs.")
        originals = tensor_from_frames(archive["frames"])
        registration = tensor_from_frames(archive["registration_frames"])
        indices = archive["frame_indices"]
        emd_sha256 = archive["emd_sha256"].item()

    def checkpoint(number: int, stage: StageResult) -> None:
        save_npz(
            output.with_name(f"{output.stem}.stage{number}.npz"), frame_indices=indices,
            regularization_weight=stage.regularization_weight,
            fields=stage.fields.cpu().numpy(), shared=stage.shared.cpu().numpy(),
            target=stage.target.cpu().numpy(), mean=stage.mean.cpu().numpy(),
            median=stage.median.cpu().numpy(), valid_counts=stage.valid_counts.cpu().numpy(),
        )
        monitor.checkpoint(number)

    with TerminalProgress(config, originals, progress) as monitor:
        result = JointRegistration(config, device=device).fit(
            originals, registration_images=registration, return_aligned=True,
            stage_callback=checkpoint, level_callback=monitor.level_done,
        )
    manifest = {
        "config": asdict(config),
        "device": device,
        "device_name": torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else "CPU",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "torch_cpu_threads": torch.get_num_threads(),
        "dtype": "float32",
        "elapsed_seconds": result.elapsed_seconds,
        "peak_gpu_bytes": result.peak_gpu_bytes,
        "emd_sha256": emd_sha256,
        "parameters_sha256": parameters_hash,
    }
    save_npz(
        output, frame_indices=indices, fields=result.displacements.cpu().numpy(),
        shared=result.shared_correction.cpu().numpy(), mean=result.reconstruction.cpu().numpy(),
        aligned=result.aligned_frames.cpu().numpy(), valid_counts=result.valid_counts.cpu().numpy(),
        manifest=json.dumps(manifest, sort_keys=True),
        diagnostics=json.dumps([asdict(entry) for entry in result.diagnostics], separators=(",", ":")),
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calculation", type=Path, default=Path("data/reference20_cpp"))
    parser.add_argument("--emd", type=Path, default=Path("data/example.emd"))
    parser.add_argument("--inputs", type=Path, default=Path("data/reference20_inputs.npz"))
    parser.add_argument("--output", type=Path, default=Path("data/gpu20.npz"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--weak-gradient", action="store_true")
    parser.add_argument("--reference-schedule", action="store_true")
    parser.add_argument(
        "--progress", choices=("auto", "always", "never"), default="auto",
        help="Show live progress on stderr. Auto logs only milestones when redirected.",
    )
    args = parser.parse_args()
    if not args.inputs.is_file():
        cache_inputs(args.calculation, args.emd, args.inputs)
    run_gpu(
        args.inputs, args.calculation, args.output, batch_size=args.batch_size,
        iterations=args.iterations, device=args.device, force=args.force,
        weak_gradient=args.weak_gradient, reference_schedule=args.reference_schedule,
        progress=args.progress,
    )


if __name__ == "__main__":
    main()
