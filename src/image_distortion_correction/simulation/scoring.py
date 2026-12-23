"""All fields are (dx, dy) in scan pixels, before crystal rotation."""
import numpy as np
import torch
from ..deformation import pull


def residual(truth, offsets):
    if truth.shape != offsets.shape or truth.ndim != 4 or truth.shape[1] != 2:
        raise ValueError("Expected matching [frame,2,y,x] fields")
    p = torch.as_tensor(np.array(offsets, dtype=np.float32, copy=True))
    if not torch.isfinite(p).all():
        raise ValueError("Nonfinite prediction")
    sampled, valid = pull(torch.as_tensor(truth, dtype=p.dtype), p)
    return (p + sampled).numpy(), valid[:, 0].numpy()


def summarize(errors, valid, pm_per_px, common=None):
    """Use the same pixels in every frame and every compared method."""
    mask = valid.all(0)
    if common is not None:
        mask &= common
    if not mask.any():
        raise ValueError("Empty common support")
    mean = errors.mean(0, dtype=np.float64)
    rows = []
    for i, field in enumerate(errors):
        row = dict(frame=i, coverage=float(valid[i].mean()), common=float(mask.mean()))
        for key, delta in (("absolute", field), ("relative", field - mean)):
            dx, dy = delta[:, mask] * pm_per_px
            r = np.hypot(dx, dy)
            if not np.isfinite(r).all():
                raise ValueError("Nonfinite residual")
            for name, value in zip(("mean", "median", "rmse", "p95", "dx", "dy"),
                                   (r.mean(), np.median(r), np.sqrt(np.mean(r**2)),
                                    np.percentile(r, 95), dx.mean(), dy.mean())):
                row[f"{key}_{name}_pm"] = float(value)
        rows.append(row)
    return rows
