"""Train the expanded neural baseline with guarded validation strips."""
import numpy as np
from eual4_joint import run

STRIPS = [(110, 150), (320, 360), (690, 730)]


def columns(width):
    mask = np.ones(width, bool)
    for lo, hi in STRIPS:
        mask[lo-14:hi+14] = False
    return np.flatnonzero(mask)


if __name__ == "__main__":
    for morph, width in enumerate((981, 1024)):
        run(True, True, True, bool(morph), "jitter_base",
            dict(ranks=(15, 32), ceiling=160), columns(width))
