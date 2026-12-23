import hashlib
import json
import os
from pathlib import Path

import numpy as np


def seed(*keys):
    data = json.dumps(keys, sort_keys=True).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], 'little')


def read_config(path):
    c = json.loads(Path(path).read_text())
    if (c["version"] != 1 or c["frames"] < 2 or c["size"] < 2
            or c["reference_A"] <= c["fov_A"] or c["fov_A"] <= 0
            or c["dwell_s"] <= 0 or c["flyback_s"] < 0 or c["wander_s"] <= 0
            or c["phonons"] < 1 or c["reference_size"] < 8
            or not c["frequencies"] or min(c["frequencies"]) <= 0
            or set(c["angles"]) != {"STO", "hBN"} or "control" in c["regimes"]
            or any(len(v) != 4 or min(v) < 0 or v[0] > .5 for v in c["regimes"].values())
            or any(d is not None and d <= 0 for d in c["doses"])
            or any(not v or len(set(v)) != len(v) for v in [c["doses"], *c["angles"].values()])):
        raise ValueError("Invalid simulation recipe")
    json.dumps(c, allow_nan=False)
    return c


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    if path.suffix == ".npy":
        with tmp.open("wb") as file:
            np.save(file, value, allow_pickle=False)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def cases(c, stage):
    if stage == "check":
        yield "vibration", 0, "STO", 45, 1000
        yield "vibration", 0, "hBN", 30, 100
        return
    for i in range(5 if stage == "expand" else 1):
        for regime in [*c["regimes"], *(["control"] if not i else [])]:
            for material, angles in c["angles"].items():
                for angle in angles:
                    for dose in c["doses"]:
                        yield regime, i, material, angle, dose
