"""Float32 replay and agreement diagnostics for cached reference and GPU artifacts."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .deformation import _coordinates
from .reconstruction import wrapper_reconstruction
from .reference import sha256


@dataclass(frozen=True)
class Limits:
    image_relative_l2: float
    per_frame_mean_epe: float
    per_frame_p95_epe: float


def _image_error(estimate: Tensor, reference: Tensor) -> float:
    denominator = torch.linalg.vector_norm(reference)
    if not denominator > 0:
        raise ValueError("Relative image error is undefined for an all-zero reference.")
    return (torch.linalg.vector_norm(estimate - reference) / denominator).item()


def compare(
    estimated_image: Tensor,
    estimated_fields: Tensor,
    reference_image: Tensor,
    reference_fields: Tensor,
    *,
    interior: int,
) -> dict:
    """Measure the full frame and a fixed, symmetric interior region."""
    values = (estimated_image, estimated_fields, reference_image, reference_fields)
    if any(value.dtype != torch.float32 or not value.isfinite().all() for value in values):
        raise ValueError("Validation requires finite Float32 arrays.")
    if estimated_image.shape != reference_image.shape or estimated_fields.shape != reference_fields.shape:
        raise ValueError("Estimated and reference array shapes differ.")
    if reference_fields.ndim != 4 or reference_fields.shape[1] != 2:
        raise ValueError("Expected [N,2,H,W] fields.")
    h, w = reference_fields.shape[-2:]
    if reference_image.shape != (1, 1, h, w):
        raise ValueError("Expected [1,1,H,W] reconstructed images.")
    if not 0 < 2 * interior < min(h, w):
        raise ValueError("The predefined interior rim must leave at least one pixel per axis.")
    inner = (slice(interior, -interior), slice(interior, -interior))
    delta = estimated_fields - reference_fields
    endpoint = torch.linalg.vector_norm(delta, dim=1)
    reference_valid = _coordinates(reference_fields, (h, w), (0, 0))[-1]
    estimated_valid = _coordinates(estimated_fields, (h, w), (0, 0))[-1]

    def region(region_slice: tuple[slice, slice]) -> dict:
        def extract(value: Tensor) -> Tensor:
            return value[..., region_slice[0], region_slice[1]]

        pixels = extract(endpoint).flatten(1)
        signed = extract(delta).flatten(2).mean(dim=2)
        return {
            "image_relative_l2": _image_error(extract(estimated_image), extract(reference_image)),
            "mean_epe": pixels.mean(dim=1).tolist(),
            "p95_epe": torch.quantile(pixels, 0.95, dim=1).tolist(),
            "mean_signed_dx": signed[:, 0].tolist(),
            "mean_signed_dy": signed[:, 1].tolist(),
            "reference_coverage": extract(reference_valid).float().flatten(1).mean(1).tolist(),
            "estimated_coverage": extract(estimated_valid).float().flatten(1).mean(1).tolist(),
        }

    edges = torch.ones((h, w), device=reference_fields.device, dtype=torch.bool)
    edges[inner] = False
    return {
        "full": region((slice(None), slice(None))),
        "interior": region(inner),
        "edge": {
            "reference_coverage": reference_valid[:, 0, edges].float().mean(1).tolist(),
            "estimated_coverage": estimated_valid[:, 0, edges].float().mean(1).tolist(),
            "coverage_disagreement": (
                reference_valid[:, 0, edges] != estimated_valid[:, 0, edges]
            ).float().mean(1).tolist(),
        },
        "interior_margin": interior,
    }


def reference_arrays(path: Path, device: str = "cpu") -> tuple[Tensor, Tensor, Tensor]:
    """Use the wrapper outputs and convert native normalized offsets to Float32 pixels."""
    with np.load(path, allow_pickle=False) as archive:
        frames = torch.from_numpy(archive["frames"].astype(np.float32))[:, None].to(device)
        mean = torch.from_numpy(archive["mean"].astype(np.float32)).reshape(1, 1, *frames.shape[-2:]).to(device)
        native = archive["fields_normalized"]
        pixel = (native * (max(frames.shape[-2:]) - 1)).astype(np.float32)
        fields = torch.from_numpy(pixel).to(device)
    return frames, mean, fields


def verify_wrapper_replay(path: Path, device: str = "cpu") -> dict:
    """Compare native SciPy replays and Float32 nearest-neighbor on cached reference fields."""
    from scipy.ndimage import map_coordinates

    frames, mean, fields = reference_arrays(path, device)
    result, coverage, _ = wrapper_reconstruction(frames, fields)
    changed = 0
    max_abs = 0.0
    with np.load(path, allow_pickle=False) as archive:
        native = archive["fields_normalized"]
        originals = archive["frames"]
        aligned = archive["registered"]
        h, w = originals.shape[-2:]
        lattice = np.mgrid[:h, :w]
        for original, offset, saved, converted in zip(originals, native, aligned, fields.split(1), strict=True):
            replay = map_coordinates(
                original, lattice + offset[::-1] * (max(h, w) - 1), order=0, mode="constant",
            )
            np.testing.assert_array_equal(replay, saved)
            _, _, sampled = wrapper_reconstruction(
                torch.from_numpy(original.astype(np.float32))[None, None].to(device),
                converted, return_aligned=True,
            )
            converted_coords = lattice + converted[0].cpu().numpy()[::-1].astype(np.float64)
            converted_scipy = map_coordinates(
                original.astype(np.float32), converted_coords, order=0, mode="constant",
            )
            np.testing.assert_array_equal(sampled[0, 0].cpu().numpy(), converted_scipy)
            expected = torch.from_numpy(saved.astype(np.float32)).to(device)
            error = (sampled[0, 0] - expected).abs()
            changed += error.count_nonzero().item()
            max_abs = max(max_abs, error.max().item())
    return {
        "native_scipy_matches_wrapper": True,
        "float32_sampler_matches_scipy": True,
        "float32_changed_samples": changed,
        "float32_max_absolute_intensity_difference": max_abs,
        "float32_mean_relative_l2": _image_error(result, mean),
        "minimum_valid_frames": int(coverage.min()),
    }


def _limits(reports: list[dict], region: str) -> Limits:
    rows = [report[region] for report in reports]
    return Limits(
        max(row["image_relative_l2"] for row in rows),
        max(max(row["mean_epe"]) for row in rows),
        max(max(row["p95_epe"]) for row in rows),
    )


def freeze_engineering_limits(
    reference: Path,
    destination: Path,
    *,
    margin: int,
    shift_pixels: float,
    rationale: str,
    repeats: tuple[Path, ...] = (),
    device: str = "cpu",
) -> dict:
    """Record repeatability and sensitivity before reading any GPU estimates."""
    if not 0 < shift_pixels or not np.isfinite(shift_pixels) or not rationale.strip():
        raise ValueError("A positive physical perturbation and rationale are required.")
    frames, mean, fields = reference_arrays(reference, device)
    repeatability = []
    for repeat in repeats:
        rep_frames, rep_mean, rep_fields = reference_arrays(repeat, device)
        if not torch.equal(frames, rep_frames):
            raise ValueError("Repeat runs must use identical frames in the same order.")
        repeatability.append(compare(rep_mean, rep_fields, mean, fields, interior=margin))
    base_replay, _, _ = wrapper_reconstruction(frames, fields)
    sensitivity = {}
    for axis, sign, name in ((0, 1, "+x"), (0, -1, "-x"), (1, 1, "+y"), (1, -1, "-y")):
        perturbation = fields.clone()
        perturbation[:, axis] += sign * shift_pixels
        shifted, _, _ = wrapper_reconstruction(frames, perturbation)
        sensitivity[name] = compare(shifted, perturbation, base_replay, fields, interior=margin)
    combined = repeatability + list(sensitivity.values())
    frozen = {
        "kind": "provisional_engineering_limit",
        "reference_sha256": sha256(reference),
        "repeat_sha256": [sha256(path) for path in repeats],
        "interior_margin": margin,
        "shift_pixels": shift_pixels,
        "rationale": rationale,
        "reference_repeatability": repeatability,
        "reference_perturbations": sensitivity,
        "thresholds": {region: asdict(_limits(combined, region)) for region in ("full", "interior")},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as file:
        json.dump(frozen, file, indent=2)
        file.write("\n")
    return frozen


def agreement(
    reference: Path,
    inputs: Path,
    gpu: Path,
    *,
    margin: int,
    calibration: Path | None = None,
    device: str = "cpu",
) -> dict:
    """Compare cached results with an optional independently frozen calibration."""
    frames, ref_image, ref_fields = reference_arrays(reference, device)
    limits = None
    if calibration is not None:
        frozen = json.loads(calibration.read_text(encoding="utf-8"))
        if frozen["reference_sha256"] != sha256(reference) or frozen["interior_margin"] != margin:
            raise ValueError("Frozen calibration refers to different reference data or mask.")
        limits = frozen["thresholds"]
    with np.load(reference, allow_pickle=False) as cpu, np.load(inputs, allow_pickle=False) as source:
        input_indices = source["frame_indices"]
        if "frame_indices" in cpu:
            np.testing.assert_array_equal(cpu["frame_indices"], input_indices)
        np.testing.assert_array_equal(cpu["frames"], source["frames"])
        parameters_sha256 = source["parameters_sha256"].item()
        emd_sha256 = source["emd_sha256"].item()
        if "manifest" in cpu:
            native_manifest = json.loads(cpu["manifest"].item())
            if native_manifest.get("input_parameters_sha256", parameters_sha256) != parameters_sha256:
                raise ValueError("Native outputs and cached inputs use different settings.")
    with np.load(gpu, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["frame_indices"], input_indices)
        manifest = json.loads(archive["manifest"].item())
        if manifest["parameters_sha256"] != parameters_sha256 or manifest["emd_sha256"] != emd_sha256:
            raise ValueError("GPU artifacts and the prepared reference use different settings or input data.")
        est_image = torch.from_numpy(archive["mean"]).to(device)
        est_fields = torch.from_numpy(archive["fields"]).to(device)
    report = compare(est_image, est_fields, ref_image, ref_fields, interior=margin)
    report["frame_indices"] = input_indices.tolist()
    report["gpu_benchmark"] = manifest
    gates = {}
    if limits is not None:
        for name, values in limits.items():
            region = report[name]
            field_pass = [
                mean <= values["per_frame_mean_epe"] and p95 <= values["per_frame_p95_epe"]
                for mean, p95 in zip(region["mean_epe"], region["p95_epe"], strict=True)
            ]
            gates[name] = {
                "image_pass": region["image_relative_l2"] <= values["image_relative_l2"],
                "field_pass": field_pass,
            }
    report["acceptance"] = gates or None
    report["passes"] = (
        all(value["image_pass"] and all(value["field_pass"]) for value in gates.values())
        if gates else None
    )
    return report
