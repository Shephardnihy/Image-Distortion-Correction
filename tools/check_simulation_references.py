"""Run small abTEM convergence checks independently of the production scans."""
from pathlib import Path
import argparse

import numpy as np

from image_distortion_correction.simulation.config import read_config, save
from image_distortion_correction.simulation.references import simulate


def check(c, root, device):
    out = {}
    for material in c["angles"]:
        images = []
        for tag, options in (("", {}), ("_double", {"count": 2*c["phonons"]}),
                             ("_potential", {}), ("_fine", {"fine": True})):
            print(material, tag, flush=True)
            recipe = dict(c, stem=dict(c["stem"], potential_step_A=.032)) if tag == "_potential" else c
            images.append(simulate(recipe, material, root/(material+tag), patch=True,
                                   device=device, **options))
        a = images[0]
        out[material] = dict(mean=float(a.mean()))
        for name, b in zip(("double", "potential", "fine"), images[1:]):
            peak = lambda x: np.array(np.unravel_index(x.argmax(), x.shape))
            out[material][name] = dict(relative_mean_change=float(b.mean()/a.mean()-1),
                                       relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(a)),
                                       peak_shift_pm=float(np.linalg.norm(peak(a)-peak(b))*200/len(a)))
        print(out[material], flush=True)
        save(root/"convergence.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/simulation.json")
    p.add_argument("--root", type=Path, default=Path("data/simulation/patch"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    check(read_config(args.config), args.root, args.device)
