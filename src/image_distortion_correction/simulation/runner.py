"""Persistent one-case work queue. Each fit has its own atomic checkpoint."""
import csv
import hashlib
import importlib.metadata
import itertools
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..models import MODEL_METHODS, fit_model
from .config import cases, seed, save
from .motion import accepted
from .references import load_reference
from .render import warp, observe
from .scoring import residual, summarize


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def experiment(c, refs, device, options):
    package = Path(__file__).resolve().parents[1]
    code = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        code.update(path.read_bytes())
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        rev = "unknown"
    return dict(recipe=c, code=code.hexdigest(), revision=rev,
                models=MODEL_METHODS, options=options, python=platform.python_version(),
                versions={p: importlib.metadata.version(p) for p in ["numpy", "torch", "scipy"]},
                device=str(device), gpu=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
                references={k: digest(v) for k,v in refs.items()})


def fit_one(stack, model, device, options, init):
    torch.manual_seed(init)
    np.random.seed(init)
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    fit = fit_model(stack, model, device=device, **options)
    if cuda:
        torch.cuda.synchronize(device)
    return fit.fields, perf_counter()-start, torch.cuda.max_memory_allocated(device) if cuda else 0


def run_stack(folder, key, stack, truth, c, device, options, keep=False):
    # Persist offsets until the common support for all successful fits is known.
    record = folder/"scores.json"
    if record.exists():
        return json.loads(record.read_text())
    runs = {}
    common = np.ones(truth.shape[-2:], bool)
    stack_hash = digest(stack)
    for label, model in MODEL_METHODS.items():
        status = folder/f"{model}.json"
        field = folder/f"{model}.npy"
        if status.exists():
            meta = json.loads(status.read_text())
            if meta["stack"] != stack_hash:
                raise ValueError("Stack changed during resume")
        else:
            init = seed(c["seed"], "fit", key, model)
            meta = dict(method=label, init=init, stack=stack_hash)
            print(folder.name, label, flush=True)
            try:
                p, elapsed, peak = fit_one(stack, model, device, options, init)
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower():
                    raise
                meta.update(error=str(exc))
            else:
                save(field, p)
                meta.update(seconds=elapsed, peak_bytes=peak, field_hash=digest(p))
                del p
            save(status, meta)
        runs[model] = meta
        if "error" not in meta:
            p = np.load(field, mmap_mode="r")
            if digest(p) != meta["field_hash"]:
                raise ValueError("Corrupt field checkpoint")
            _, valid = residual(truth, p)
            del p
            if not valid.all(0).any():
                meta["error"] = "Empty frame intersection"
            else:
                common &= valid.all(0)
    for model, meta in runs.items():
        if "error" in meta:
            continue
        if not common.any():
            meta["error"] = "No common method support"
            continue
        e, valid = residual(truth, np.load(folder/f"{model}.npy", mmap_mode="r"))
        meta["frames"] = summarize(e, valid, 100*c["fov_A"]/c["size"], common)
        del e
    result = dict(key=key, truth=digest(truth), runs=runs)
    save(record, result)
    if not keep:
        for model, meta in runs.items():
            if "frames" in meta:
                (folder/f"{model}.npy").unlink()
    return result


def run(c, root, stage, device="cpu", options=None, limit=None):
    options = dict(preset="auto", **(options or {}))
    refs = {k: load_reference(c, root/"references", k) for k in c["angles"]}
    manifest = experiment(c, refs, device, options)
    path = root/"manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        if any(old[k] != v for k,v in manifest.items() if k != "revision"):
            raise ValueError("Incompatible run. Use a fresh output directory")
    else:
        save(path, manifest)
    done = 0
    for (regime, i), group in itertools.groupby(cases(c, stage), key=lambda k:k[:2]):
        u = None
        prev = None
        for key in group:
            _, _, material, angle, dose = key
            folder = root/"results"/"_".join(map(str,key))
            if (folder/"scores.json").exists():
                continue
            if limit is not None and done >= limit:
                return
            if u is None:
                u, attempt = accepted(c, regime, i)
                save(root/"motions"/f"{regime}_{i}.json",
                     dict(rejections=attempt, seed=seed(c["seed"], "motion", regime, i, attempt),
                          truth=digest(u)))
            if prev != (material, angle):
                clean = warp(c, refs[material], angle, u)
                prev = material, angle
            noise = seed(c["seed"], "noise", key)
            save(folder/"input.json", dict(key=key, noise_seed=noise, attempt=attempt))
            result = run_stack(folder, key, observe(c, clean, dose, noise), u, c,
                               device, options, keep=stage=="check")
            done += 1
            errors = [m["error"] for m in result["runs"].values() if "error" in m]
            if errors:
                print("Failed fits:", errors, flush=True)
            if len(errors) == len(MODEL_METHODS):
                raise RuntimeError("All methods failed. Inspect scores.json before continuing.")


def report(root):
    rows = []
    for path in sorted((root/"results").glob("*/scores.json")):
        data = json.loads(path.read_text())
        regime, i, specimen, angle, dose = data["key"]
        for meta in data["runs"].values():
            row = dict(regime=regime, seed=i, specimen=specimen, angle=angle,
                       dose=dose if dose is not None else "clean", method=meta["method"],
                       seconds=meta.get("seconds"), peak_bytes=meta.get("peak_bytes"),
                       error=meta.get("error",""))
            frames = meta.get("frames", [])
            if frames:
                for k in frames[0]:
                    if k == "frame":
                        continue
                    values = np.array([f[k] for f in frames])
                    row[k] = np.sqrt(np.mean(values**2)) if "rmse" in k else values.mean()
            rows.append(row)
    if not rows:
        raise ValueError("No scored stacks")
    with (root/"summary.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), sum(bool(row["error"]) for row in rows)
