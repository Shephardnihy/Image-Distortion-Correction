"""Export 4D-STEM probe coordinates for PtyRAD's foldslice_hdf5 loader."""

from pathlib import Path

import h5py
import numpy as np


def rotate_positions(xy, degrees, *, center=None):
    """Rotate (..., x/y) in Å about the centroid using PtyRAD's scan angle sign."""
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim < 2 or xy.shape[-1] != 2 or not xy.size or not np.isfinite(xy).all():
        raise ValueError("Expected finite, nonempty (..., 2) positions in x,y order")
    if center is None:
        center = xy.reshape(-1, 2).mean(axis=0)
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    # Row vectors in (x,y) instead of PtyRAD's (y,x). Positive angles take +x toward -y.
    return (xy - center) @ np.array([[c, -s], [s, c]]) + center


def export_ptyrad(xy, folder, method, degrees):
    """Rotate once, center, then invert PtyRAD 1.0's sign and scan-order changes."""
    rotated = rotate_positions(xy, degrees)
    flat = rotated.reshape(-1, 2)
    if not np.isfinite(flat).all():
        raise ValueError("Invalid rotated coordinates")
    center = flat.mean(axis=0)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"positions_{method}_{degrees:g}deg.h5"
    with h5py.File(path, "w") as f:
        # _load_pos_from_foldslice stacks (-ppY, -ppX), divides by dx, reverses
        # the rows, then adds the object canvas offset. ppX and ppY are 1-D.
        f["ppX"], f["ppY"] = (center - flat[::-1]).T
        f.attrs.update(
            method=method,
            rotation_deg=degrees,
            units="angstrom",
            center_xy_A=center,
            scan_shape=rotated.shape[:-1],
        )
    return rotated, path


def dataset12_recipe(h5_path, dataset):
    """Copy the native dataset 12 recipe with the exported positions, if available."""
    import yaml

    dataset = Path(dataset)
    template = dataset / "Parameters_ptyrad_pixel.yml"
    if not template.is_file():
        return None
    cfg = yaml.safe_load(template.read_text(encoding="utf-8"))
    init = cfg["init_params"]
    cache = dataset.parents[1] / init["meas_params"]["path"]
    if not cache.is_file():
        return None
    with h5py.File(h5_path) as f:
        shape = (init["pos_N_scan_slow"], init["pos_N_scan_fast"])
        if tuple(f.attrs["scan_shape"]) != shape:
            raise ValueError(f"Expected scan shape {shape} for the EuAl4 recipe")
    init["meas_params"]["path"] = cache.resolve().as_posix()
    init.update(
        pos_source="foldslice_hdf5",
        pos_params=h5_path.resolve().as_posix(),
        pos_scan_flipT=None,
        pos_scan_affine=None,
        pos_scan_rand_std=None,
    )
    runs = h5_path.parent / "ptyrad_runs" / h5_path.stem
    cfg["recon_params"]["output_dir"] = runs.resolve().as_posix() + "/"
    recipe = h5_path.with_suffix(".yml")
    recipe.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return recipe
