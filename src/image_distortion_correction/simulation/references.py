"""Only this module needs the optional abTEM and ASE dependencies."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import constants, integrate, ndimage
from scipy.fft import next_fast_len

from .config import save, seed


def sigmas(material, stem):
    if material == "STO":
        return {k: np.sqrt(v) for k, v in stem[material]["msd_A2"].items()}
    # Isotropic Debye approximation, see docs/simulation.md.
    theta = stem[material]["debye_K"]
    t = stem["temperature_K"] / theta
    term = .25 + t*t * integrate.quad(lambda x: x / np.expm1(x), 0, 1/t)[0]
    u = 3 * constants.hbar**2 * term * 1e20 / (constants.k * theta * constants.u)
    return {k: np.sqrt(u / m) for k, m in dict(B=10.81, N=14.007).items()}


def specimen(material, width, stem):
    from ase import Atoms
    if material == "STO":
        a = stem[material]["a_A"]
        unit = Atoms("SrTiO3", scaled_positions=[[0,0,0],[.5,.5,.5],[.5,.5,0],
                                                  [0,.5,.5],[.5,0,.5]],
                     cell=[a]*3, pbc=True)
        unit.positions[:, 2] += a/4
        nz = stem[material]["cells_z"]
    elif material == "hBN":
        a = stem[material]["a_A"]
        unit = Atoms("BNBN", scaled_positions=[[0,0,.5],[0,1/3,.5],
                                                 [.5,.5,.5],[.5,5/6,.5]],
                     cell=[a,a*np.sqrt(3),stem[material]["cell_z_A"]], pbc=True)
        nz = 1
    else:
        raise ValueError(material)
    nx, ny = np.ceil((width+8)/unit.cell.lengths()[:2]).astype(int)
    return unit.repeat((nx, ny, nz))


def scan_grid(probe, width, *, fine=False):
    """Cover exactly width Å with pixel centers no farther apart than Nyquist."""
    sampling = probe.aperture.nyquist_sampling
    print(f"Nyquist sampling = {sampling:.3f} Å/pixel", flush=True)
    g = int(np.ceil(width / sampling)) * (2 if fine else 1)
    return g, width / g


def interpolate(raw, n):
    """Pixel-centered cubic interpolation of a nonperiodic crop."""
    return ndimage.zoom(raw, n/len(raw), order=3, grid_mode=True, mode="reflect")


def save_measurement(target, raw, metadata):
    """Persist the assembled Nyquist scan in abTEM's native (x,y) order."""
    import abtem
    path = target.with_suffix(".zarr.zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(f".{os.getpid()}.tmp.zarr.zip")
    study = dict(metadata, native_sha256=hashlib.sha256(np.ascontiguousarray(raw)).hexdigest())
    measurement = abtem.Images(
        np.ascontiguousarray(raw.T), sampling=study["scan_step_A"],
        metadata={"label": "HAADF", "units": "fraction", "energy": study["stem"]["energy_eV"],
                  "study": study},
    )
    measurement.to_zarr(str(tmp), overwrite=True)
    tmp.replace(path)
    return path


def measure(c, material, target, *, patch=False, fine=False, count=None, device="cpu"):
    """Generate only the native detector measurement, without interpolation."""
    path = target.with_suffix(".zarr.zip")
    if path.exists():
        return path
    if device == "gpu" and os.name == "nt" and os.getenv("CUDA_PATH"):
        dll_dir = Path(os.environ["CUDA_PATH"])/"bin"/"x64"
        if dll_dir.exists():
            dll_handle = os.add_dll_directory(str(dll_dir))
    import abtem
    from ase import __version__ as ase_version
    width = 2.0 if patch else c["reference_A"]
    stem = c["stem"]
    atoms = specimen(material, width, stem)
    extent = atoms.cell.lengths()
    count = count or c["phonons"]
    cell_grid = tuple(next_fast_len(int(np.ceil(x/(.032 if fine else stem["potential_step_A"]))))
                      for x in extent[:2])
    center = extent[:2]/2
    configs = tuple(seed(c["seed"], "phonon", material, j) for j in range(count))
    fp = abtem.FrozenPhonons(atoms, num_configs=count, sigmas=sigmas(material, stem),
                             seed=configs, ensemble_mean=True)
    potential = abtem.Potential(fp, gpts=cell_grid, device=device,
                                parametrization=stem["parametrization"], projection=stem["projection"],
                                slice_thickness=stem[material]["slice_A"])
    probe = abtem.Probe(energy=stem["energy_eV"], semiangle_cutoff=stem["convergence_mrad"],
                        defocus=stem["defocus_A"], Cs=stem["Cs_A"], device=device)
    probe.grid.match(potential)
    g, delta = scan_grid(probe, width, fine=fine)
    print(f"{material}: {g} × {g} probe positions", flush=True)
    start = center - width/2 + delta/2
    inner, outer = stem["haadf_mrad"]
    if min(probe.cutoff_angles) < outer or delta > probe.aperture.nyquist_sampling:
        raise ValueError("Insufficient detector or probe sampling")
    detector = abtem.AnnularDetector(inner=inner, outer=outer)
    # Bound Dask graph size. Each block uses the entire crystal and the same
    # frozen configurations. Only the requested probe coordinates change.
    raw = np.empty((g, g), dtype=np.float32)
    signature = seed(stem, width, g, c["seed"], material, count, fine, abtem.__version__, ase_version, device)
    block = g if patch else 32
    for ix in range(0, g, block):
        for iy in range(0, g, block):
            nx, ny = min(block, g-ix), min(block, g-iy)
            cache = target.parent/"blocks"/f"{material}_{signature}_{ix}_{iy}.npy"
            if not patch and cache.exists():
                part = np.load(cache)
            else:
                lower = start + delta*np.array([ix, iy])
                upper = lower + delta*np.array([nx, ny])
                scan = abtem.GridScan(start=tuple(lower), end=tuple(upper),
                                      gpts=(nx, ny), endpoint=False)
                with abtem.config.set({"fft":"numpy"}):
                    result = probe.scan(potential, scan=scan, detectors=detector,
                                        max_batch=8 if patch else 2, lazy=True)
                    result.compute(scheduler="single-threaded", progress_bar=False)
                part = result.array
                if hasattr(part, "get"):
                    part = part.get()
                part = np.asarray(part).T
                if not patch:
                    print(material, "block", ix, iy, "of", g, flush=True)
                    save(cache, part)
            if part.shape != (ny, nx):
                raise ValueError("Unexpected detector grid")
            raw[iy:iy+ny, ix:ix+nx] = part
    if raw.shape != (g,g) or not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
        raise ValueError("Invalid abTEM HAADF probabilities")
    metadata = dict(material=material, width_A=width, grid=g, cell_A=extent.tolist(),
                    nyquist_A=probe.aperture.nyquist_sampling, scan_step_A=delta,
                    fine=fine, patch=patch, scan_start_A=start.tolist(),
                    potential_grid=cell_grid, sigmas_A=sigmas(material, stem), configs=count, stem=stem,
                    source_seed=c["seed"], abtem=abtem.__version__, ase=ase_version)
    return save_measurement(target, raw, metadata)


def postprocess(c, material, target, *, patch=False, fine=False, count=None):
    """Always read the saved measurement, even immediately after a new scan."""
    import abtem
    path = target.with_suffix(".zarr.zip")
    measurement = abtem.from_zarr(str(path)).compute()
    metadata = dict(measurement.metadata["study"])
    raw = np.ascontiguousarray(measurement.array.T)
    width = 2.0 if patch else c["reference_A"]
    n = 32 if patch else c["reference_size"]
    expected = dict(material=material, width_A=width, configs=count or c["phonons"],
                    stem=c["stem"], source_seed=c["seed"], patch=patch, fine=fine)
    if (any(metadata.get(k) != v for k, v in expected.items())
            or raw.shape != (metadata["grid"],)*2
            or not np.allclose(measurement.sampling, width / metadata["grid"])
            or hashlib.sha256(raw).hexdigest() != metadata["native_sha256"]):
        raise ValueError(f"Incompatible or damaged measurement: {path}")
    image = interpolate(raw, n)
    metadata.update(interpolated_size=n, interpolated_step_A=width/n,
                    min_raw=float(raw.min()), mean=float(raw.mean()),
                    overshoot_fraction=float(np.mean((image < 0) | (image > 1))))
    if metadata["overshoot_fraction"] > .01:
        raise ValueError("Excess interpolation overshoot, refine probe sampling")
    image = np.clip(image, 0, 1).astype("f")
    metadata["sha256"] = hashlib.sha256(image).hexdigest()
    save(target.with_suffix(".npy"), image)
    save(target.with_suffix(".json"), metadata)
    return image


def simulate(c, material, target, *, device="cpu", **options):
    measure(c, material, target, device=device, **options)
    return postprocess(c, material, target, **options)


def load_reference(c, directory, material):
    path = Path(directory)/material
    meta = json.loads(path.with_suffix(".json").read_text())
    a = np.load(path.with_suffix(".npy"))
    if (meta["material"] != material or meta["width_A"] != c["reference_A"]
            or meta.get("stem") != c["stem"]
            or meta["configs"] != c["phonons"] or meta["source_seed"] != c["seed"]
            or a.shape != (c["reference_size"],)*2 or hashlib.sha256(a).hexdigest() != meta["sha256"]):
        raise ValueError("Reference mismatch")
    return a
