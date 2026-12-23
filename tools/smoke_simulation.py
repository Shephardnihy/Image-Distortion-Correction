"""Exercise the whole registration and reporting path with nonphysical test patterns."""
import argparse
from pathlib import Path
import numpy as np
import torch
from image_distortion_correction.simulation.config import save, read_config
from image_distortion_correction.simulation.runner import digest, run, report


def smoke(root, device):
    c = dict(read_config("configs/simulation.json"), size=192, frames=3,
             fov_A=20, reference_A=48, reference_size=512)
    axis = (np.arange(512)-255.5)*48/512
    y, x = np.meshgrid(axis, axis, indexing="ij")
    for material, a in [("STO", 3.905), ("hBN", 2.504)]:
        # Arbitrary smooth periodic signal, deliberately independent of abTEM.
        r = (.04+.006*(np.cos(2*np.pi*x/a)+np.cos(2*np.pi*y/a))).astype("f")
        path = root/"references"/material
        save(path.with_suffix(".npy"), r)
        save(path.with_suffix(".json"), dict(material=material, width_A=48,
             configs=16, source_seed=c["seed"], sha256=digest(r), synthetic_fixture=True, stem=c["stem"]))
    run(c, root, "check", device, dict(iterations=1, steps=2, refine_steps=1))
    print(report(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--root", type=Path, default=Path("data/simulation-smoke"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    smoke(args.root, args.device)
