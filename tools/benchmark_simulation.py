"""Standalone entry point. Invoke from the repository root."""
import argparse
from pathlib import Path
from image_distortion_correction.simulation.config import read_config, cases
from image_distortion_correction.simulation.references import measure, postprocess
from image_distortion_correction.simulation.runner import run, report, MODEL_METHODS


def preview(path):
    """Verify the full native archive before rendering a calibrated overview."""
    import abtem
    import numpy as np
    from matplotlib.figure import Figure
    from image_distortion_correction.simulation.runner import digest

    data = abtem.from_zarr(str(path)).compute()
    meta = data.metadata["study"]
    image = np.asarray(data.array).T
    if meta["patch"] or digest(image) != meta["native_sha256"]:
        raise ValueError(f"Invalid production measurement {path}")
    extent = meta["width_A"]/10
    fig = Figure(figsize=(9, 8), layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(image, extent=(0, extent, extent, 0), cmap="gray",
                   interpolation="nearest")
    ax.set(xlabel="x (nm)", ylabel="y (nm)",
           title=f'{meta["material"]}   •   HAADF   •   {image.shape[0]} × {image.shape[1]} native samples')
    fig.colorbar(im, ax=ax, label="Detected fraction", shrink=.8)
    fig.savefig(path.with_suffix("").with_suffix(".png"), dpi=150)
    print(f"Verified {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["measure", "postprocess", "references", "check",
                                         "pilot", "expand", "report", "plan"])
    parser.add_argument("--config", default="configs/simulation.json")
    parser.add_argument("--root", type=Path, default=Path("data/simulation"))
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--limit", type=int, help="Stop after this many additional stacks")
    parser.add_argument("--preview", action="store_true", help="Verify and display native data after saving")
    args = parser.parse_args()
    c = read_config(args.config)
    root = args.root
    if args.stage == "plan":
        for stage in ["check", "pilot", "expand"]:
            keys = list(cases(c, stage))
            if len(set(keys)) != len(keys):
                raise ValueError("Duplicate stack")
            print(stage, len(keys), "stacks,", len(keys)*len(MODEL_METHODS), "fits")
    elif args.stage in ("measure", "postprocess", "references"):
        for material in ("hBN", "STO"):
            path = root/"references"/material
            if args.stage != "postprocess":
                archive = measure(c, material, path, device="gpu" if args.device=="cuda" else "cpu")
                print(archive, flush=True)
                if args.preview:
                    preview(archive)
            if args.stage != "measure":
                print("Reloading", material, flush=True)
                postprocess(c, material, path)
    elif args.stage == "report":
        print("Fits, failures:", report(root))
    else:
        run(c, root, args.stage, args.device, limit=args.limit)
        print("Fits, failures:", report(root))


if __name__ == "__main__":
    main()
