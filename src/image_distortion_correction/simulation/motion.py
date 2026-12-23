"""Time-continuous motion sampled at dwell centers. Positions are in scan pixels."""
import numpy as np
from scipy.signal import lfilter

from ..displacement_models import RasterTiming
from .config import seed


def ar_series(rng, n, dt, tau, rms):
    """Stationary OU samples, initial distribution included."""
    alpha = np.exp(-dt/tau)
    noise = rng.standard_normal(n) * (rms * np.sqrt(-np.expm1(-2*dt/tau)))
    noise[0] = rng.normal() * rms
    return lfilter([1.], [1., -alpha], noise)


def trajectory(c, regime, index, attempt=0):
    n, h = c["frames"], c["size"]
    field = np.zeros((n, 2, h, h), dtype="f")
    if regime == "control":
        return field
    v, wander, vib, jitter = c["regimes"][regime]
    rng = np.random.default_rng(seed(c["seed"], "motion", regime, index, attempt))
    timing = RasterTiming(c["dwell_s"], c["flyback_s"])
    line = timing.line_period(h)
    period = h * line
    t = np.arange(h)[:, None]*line + (np.arange(h)+.5)*timing.dwell
    pm = 100*c["fov_A"]/h
    f = np.array(c["frequencies"])
    directions = rng.uniform(0, 2*np.pi, len(f)+1)
    phases = rng.uniform(0, 2*np.pi, len(f))
    # Use the exact OU transition over the longer interval at line boundaries.
    tau = c["wander_s"]
    dwell = timing.dwell
    alpha = np.exp(-dwell/tau)
    gap = dwell + timing.flyback
    sigma = wander/np.sqrt(2)
    for axis, direction in enumerate((np.cos(directions), np.sin(directions))):
        rows = ar_series(rng, n*h, line, line, jitter/np.sqrt(2)).reshape(n, h)
        prev = rng.normal()*sigma
        for i in range(n):
            times = t + i*period
            x = direction[0] * (100*v) * (times - n*period/2)
            for freq, phase, d in zip(f, phases, direction[1:]):
                x += d*vib*np.sqrt(2/len(f))*np.sin((2*np.pi*freq)*times + phase)
            x += rows[i, :, None]
            innovations = rng.standard_normal((h, h))*sigma
            innovations[:, 0] *= np.sqrt(-np.expm1(-2*gap/tau))
            innovations[:, 1:] *= np.sqrt(-np.expm1(-2*dwell/tau))
            local = lfilter([1.], [1., -alpha], innovations, axis=1)
            carry = np.exp(-line/tau)
            ends = lfilter([1.], [1., -carry], local[:, -1], zi=[carry*prev])[0]
            x += local + np.r_[prev, ends[:-1]][:, None]*np.exp(-(gap+np.arange(h)*dwell)/tau)
            prev = ends[-1]
            field[i, axis] = x/pm
    return field


def accepted(c, regime, index):
    from .render import coordinates
    angles = set(a for values in c["angles"].values() for a in values)
    for attempt in range(100):
        u = trajectory(c, regime, index, attempt)
        try:
            for angle in sorted(angles, reverse=True):
                for frame in u:
                    coordinates(c, angle, frame)
        except IndexError:
            continue
        return u, attempt
    raise ValueError("No valid trajectory after 100 draws")
