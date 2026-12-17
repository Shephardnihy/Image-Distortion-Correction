"""Run the notebook 05 models on the complete low-magnification stack from the repo root."""

from pathlib import Path

import tifffile as tif
import torch

from image_distortion_correction import (
    DisplacementConfig,
    JointRegistration,
    OptimizerConfig,
    RegistrationConfig,
)


def main():
    folder = Path("data/CsV3Sb5 LowRes")
    out = folder / "trial"
    out.mkdir(exist_ok=True)
    frames = torch.from_numpy(tif.imread(folder / "Stack.tif").astype("float32")[:, None])
    for name in ("dense", "temporal_siren"):
        config = RegistrationConfig(
            initial_reference="mean",
            accumulate=False,
            batch_size=2,
            optimizer=OptimizerConfig(iterations=12),
            displacement=DisplacementConfig(model=name),
        )
        result = JointRegistration(config, device="cuda").fit(
            frames,
            return_aligned=True,
            stage_callback=lambda i, stage: print(name, i, flush=True),
        )
        aligned = result.aligned_frames[:, 0].cpu().numpy()
        print(name, result.elapsed_seconds, flush=True)
        tif.imwrite(out / (name + ".tif"), aligned, photometric="minisblack")
        del result


if __name__ == "__main__":
    main()
