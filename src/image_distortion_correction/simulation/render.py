import numpy as np
from scipy.ndimage import map_coordinates, spline_filter


def coordinates(c, angle, frame):
    """Centered pixel coordinates in y,x order. Positive rotation is towards +y."""
    n, m = c["size"], c["reference_size"]
    axis = np.arange(n, dtype="f") - (n-1)/2
    x, y = frame[0]+axis, frame[1]+axis[:, None]
    scale = m*c["fov_A"]/(n*c["reference_A"])
    co = np.float32(np.cos(np.deg2rad(angle))*scale)
    si = np.float32(np.sin(np.deg2rad(angle))*scale)
    col, row = (m-1)/2 + co*x + si*y, (m-1)/2 + co*y - si*x
    if min(row.min(), col.min()) < 1 or max(row.max(), col.max()) >= m-2:
        raise IndexError("Cubic interpolation footprint leaves reference")
    return row, col


def warp(c, image, angle, fields):
    if image.shape != (c["reference_size"],)*2:
        raise ValueError("Unexpected reference shape")
    coeff = spline_filter(image, mode="reflect")
    out = np.empty((len(fields), c["size"], c["size"]), dtype="f")
    for result, field in zip(out, fields):
        map_coordinates(coeff, coordinates(c, angle, field), order=3, mode="reflect",
                        prefilter=False, output=result)
    if not np.isfinite(out).all() or out.min() < -1e-7 or out.max() > 1.0000001:
        raise ValueError("Unphysical warped probability")
    return np.clip(out, 0, 1, out=out)


def observe(c, clean, dose, noise_seed):
    if dose is None:
        return clean.copy()
    incident = dose*(c["fov_A"]/c["size"])**2
    rng = np.random.default_rng(noise_seed)
    frames = np.empty_like(clean, dtype="f")
    for dst, src in zip(frames, clean):
        dst[:] = rng.poisson(incident*src)/incident
    return frames
