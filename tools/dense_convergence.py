"""Repeat timed_dense with a longer limit and save per-level loss histories."""
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import tifffile
import torch
from image_distortion_correction import JointRegistration, OptimizerConfig, RegistrationConfig


def run(folder, filename, name):
    out = Path("data/dense_convergence") / name
    out.mkdir(parents=True, exist_ok=True)
    cfg = RegistrationConfig(initial_reference="mean", accumulate=False, batch_size=2,
                             optimizer=OptimizerConfig(iterations=500))
    a = tifffile.imread(Path("data") / folder / filename).astype("f")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    start = perf_counter()
    with (out / "history.jsonl").open("w") as log:
        def record(level):
            row = asdict(level)
            row["seconds"] = perf_counter() - start
            print(json.dumps(row), file=log, flush=True)
            print(name, round(row["seconds"], 1), level.stage, level.operation,
                  level.frame_indices[0], level.size, len(level.history.objective)-1,
                  level.history.stop_reason, flush=True)

        result = JointRegistration(cfg, device="cuda").fit(
            torch.from_numpy(a[:,None]), return_aligned=True, level_callback=record)
    tifffile.imwrite(out / "corrected.tif", result.aligned_frames[:,0].cpu().numpy(),
                     photometric="minisblack")


if __name__ == "__main__":
    run("EuAl4_example_1", "PyImage_aligned.tif", "EuAl4")
    run("CsV3Sb5 LowRes", "Stack.tif", "CsV3Sb5")
