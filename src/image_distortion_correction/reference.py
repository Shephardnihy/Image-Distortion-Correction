"""Prepare and collect native pyMatchSeries artifacts.

This module can also run as a script under the isolated wrapper interpreter.
"""

import argparse
import bz2
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


EXAMPLE_SHA256 = "fb678bf5249375545bf135e554d122026fd5c8f7d09a212d80e0a47879605961"
WRAPPER_SOURCE = "d0da569"
MATCH_SERIES_SOURCE = "70dce669a351fd70c635fcb5c54f6027f9686b76"
HAADF_PATH = "Data/Image/c2d68b05edb44306bd0b2cca7a57ef9d/Data"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_npz(path: Path, **arrays) -> None:
    """Publish a complete archive atomically, so readers never load a partial result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False)
    pending = Path(temporary.name)
    try:
        with temporary:
            np.savez(temporary, **arrays)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def read_parameters(path: Path) -> dict:
    parameters = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or parts[0].startswith("#"):
            continue
        key, raw = parts
        raw = raw.strip()
        if raw.startswith("{") and raw.endswith("}"):
            value = [int(item) for item in raw[1:-1].split()]
        else:
            try:
                value = int(raw)
            except ValueError:
                try:
                    value = float(raw)
                except ValueError:
                    value = raw.strip('"')
        parameters[key] = value
    return parameters


def selected_indices(parameters: dict) -> np.ndarray:
    offset, count, step = (int(parameters[key]) for key in (
        "templateNumOffset", "numTemplates", "templateNumStep",
    ))
    skipped = set(parameters.get("templateSkipNums", []))
    if offset != 0 or step != 1 or 0 in skipped or count < 2:
        raise ValueError("The wrapper and C++ must use the same ordered frames beginning at frame zero.")
    return np.asarray([index for index in range(offset, count, step) if index not in skipped])


def read_q2bz(path: Path) -> np.ndarray:
    """Read a QuOcMesh scalar array while retaining its native storage precision."""
    with bz2.open(path, "rb") as stream:
        magic = stream.readline().strip()
        if magic not in {b"P8", b"P9"}:
            raise ValueError(f"Unsupported QuOcMesh header {magic!r} in {path}.")
        dimensions = stream.readline()
        while dimensions.startswith(b"#"):
            dimensions = stream.readline()
        width, height = (int(value) for value in dimensions.split())
        stream.readline()
        dtype = "<f8" if magic == b"P9" else "<f4"
        return np.frombuffer(stream.read(), dtype=dtype).reshape(height, width)


def prepare_wrapper(emd: Path, path: Path, count: int, *, iterations: int = 500) -> None:
    """Export the original example HAADF signal with the exact pyMatchSeries writer."""
    import h5py
    import hyperspy.api as hs
    from pymatchseries import MatchSeries

    if path.exists():
        raise FileExistsError(f"Use the existing calculation or choose a new path: {path}")
    if sha256(emd) != EXAMPLE_SHA256:
        raise ValueError("Example EMD SHA-256 differs from the approved HAADF benchmark.")
    signals = hs.load(emd, sum_frames=False, lazy=True, load_SI_image_stack=True, select_type="images")
    matches = [
        signal for signal in signals
        if signal.metadata.General.title == "HAADF" and signal.data.shape == (163, 512, 512)
    ]
    if len(matches) != 1 or not 2 <= count <= 163:
        raise ValueError("Expected the example HAADF stack and a selection of 2 to 163 frames.")
    signal = matches[0]
    with h5py.File(emd, "r") as master:
        np.testing.assert_array_equal(signal.data[0].compute(), master[HAADF_PATH][:, :, 0])
    calculation = MatchSeries(data=signal.data, path=path)
    calculation.configuration["lambda"] = 20
    calculation.configuration["numTemplates"] = count
    calculation.configuration["maxGDIterations"] = iterations
    calculation.configuration["templateNamePattern"] = f"input/frame_%0{calculation.metadata['digits']}d.tiff"
    # The public run() couples exact input preparation to the hours-long binary.
    calculation._MatchSeries__prepare_calculation()
    calculation.save_data(calculation.input_data_file)
    proof = {
        "emd_sha256": EXAMPLE_SHA256,
        "signal": "HAADF",
        "hyperspy_signal_index": next(i for i, item in enumerate(signals) if item is signal),
        "original_notebook_signal_index": 5,
        "shape": list(signal.data.shape),
    }
    (path / "input-provenance.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")


def cache_inputs(path: Path, emd: Path, output: Path) -> None:
    """Cache native original frames, exact TIFF arrays, source settings, and hashes."""
    import h5py
    from PIL import Image

    if sha256(emd) != EXAMPLE_SHA256:
        raise ValueError("Example EMD SHA-256 differs from the approved HAADF benchmark.")
    conf = path / "config.par"
    parameters = read_parameters(conf)
    indices = selected_indices(parameters)
    with h5py.File(path / "data.hdf5", "r") as original:
        frames = original["data"][indices]
    with h5py.File(emd, "r") as master:
        for frame, index in zip(frames, indices, strict=True):
            np.testing.assert_array_equal(frame, master[HAADF_PATH][..., index])
    tiffs = []
    tiff_hashes = []
    for index in indices:
        file = path / (parameters["templateNamePattern"] % index)
        with Image.open(file) as image:
            tiffs.append(np.asarray(image))
        tiff_hashes.append(sha256(file))
    save_npz(
        output, frames=frames, registration_frames=np.stack(tiffs), frame_indices=indices,
        parameters=conf.read_text(encoding="utf-8-sig"), parameters_sha256=sha256(conf),
        emd_sha256=EXAMPLE_SHA256, tiff_sha256=tiff_hashes,
        wrapper_source=WRAPPER_SOURCE, match_series_source=MATCH_SERIES_SOURCE,
        signal="HAADF", original_notebook_signal_index=5,
    )


def binary_metadata(executable: Path) -> dict:
    result = {"path": str(executable.resolve()), "sha256": sha256(executable)}
    for parent in executable.resolve().parents:
        metadata = parent / "conda-meta"
        if metadata.is_dir():
            candidates = sorted(metadata.glob("match-series-*.json"))
            if len(candidates) == 1:
                manifest = json.loads(candidates[0].read_text(encoding="utf-8"))
                result.update({key: manifest[key] for key in ("name", "version", "build", "channel")})
            break
    return result


def run_reference(path: Path, executable: Path, log: Path) -> None:
    """Execute the prepared run only after explicitly opting into the native CLI."""
    if (path / "output" / "stage1").exists():
        raise FileExistsError("Native stage files already exist; use this calculation or a fresh directory.")
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [str(executable.resolve()), "config.par"]
    with log.open("xb") as stream:
        subprocess.run(
            command, cwd=path, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, check=True,
        )


def stage_fields(root: Path, frame_count: int, stage: int, parameters: dict) -> np.ndarray:
    stop = parameters["stopLevel"]
    values = []
    for index in range(frame_count - int(stage == 1)):
        refined = index > 0 and not parameters.get("dontAccumulateDeformation", 0)
        level = parameters["precisionLevel"] if refined else stop
        directory = root / (f"{index}-r" if refined else str(index))
        values.append(np.stack([
            read_q2bz(directory / f"deformation_{level:02d}_{axis}.dat.bz2")
            for axis in range(2)
        ]))
    if stage == 1:
        values.insert(0, np.zeros_like(values[0]))
    return np.stack(values)


def collect_stages(path: Path, output: Path, *, executable: Path | None) -> tuple[np.ndarray, dict]:
    params = read_parameters(path / "config.par")
    indices = selected_indices(params)
    arrays = {"frame_indices": indices}
    stage_logs = []
    hashes = []
    for stage in range(1, params["numExtraStages"] + 2):
        root = path / "output" / f"stage{stage}"
        dump = root / "parameter-dump.txt"
        stage_parameter_text = dump.read_text(encoding="utf-8-sig")
        stage_lambda = read_parameters(dump)["lambda"]
        expected = params["lambda"] * (params["extraStagesLambdaFactor"] if stage > 1 else 1)
        if not np.isclose(stage_lambda, expected, atol=1e-6, rtol=0):
            raise ValueError(f"Observed stage {stage} lambda {stage_lambda}, expected {expected}.")
        stage_logs.append(stage_lambda)
        hashes.append(sha256(dump))
        prefix = f"stage{stage}"
        fields = stage_fields(root, len(indices), stage, params)
        arrays[f"{prefix}_fields_normalized"] = fields
        arrays[f"{prefix}_parameters"] = stage_parameter_text
        arrays[f"{prefix}_mean"] = read_q2bz(root / "average.q2bz")
        arrays[f"{prefix}_median"] = read_q2bz(root / "median.q2bz")
        arrays[f"{prefix}_counts"] = read_q2bz(root / "numSamples.q2bz")
        if params["reduceDeformations"]:
            arrays[f"{prefix}_reduce_def_normalized"] = np.stack([
                read_q2bz(root / f"reduceDef_{axis}.dat.bz2") for axis in range(2)
            ])
    manifest = {
        "stage_lambdas_observed": stage_logs,
        "stage_parameter_sha256": hashes,
        "input_parameters_sha256": sha256(path / "config.par"),
        "native_field_dtype": str(fields.dtype),
        "wrapper_source": WRAPPER_SOURCE,
        "match_series_source": MATCH_SERIES_SOURCE,
        "actual_binary": binary_metadata(executable) if executable else None,
    }
    save_npz(output, **arrays, manifest=json.dumps(manifest, sort_keys=True))
    return fields, manifest


def capture_wrapper(path: Path, output: Path, stages: Path, executable: Path | None) -> None:
    """Capture primary reconstructed intensities through the installed wrapper."""
    from pymatchseries import MatchSeries

    fields, manifest = collect_stages(path, stages, executable=executable)
    loaded = MatchSeries(path=path)
    indices = selected_indices(read_parameters(path / "config.par"))
    registered = loaded.get_deformed_images()
    if not isinstance(registered, np.ndarray):
        registered = registered.compute()
    mean = registered.mean(axis=0)
    save_npz(
        output, frames=np.asarray(loaded.image_data[indices]), registered=registered, mean=mean,
        fields_normalized=fields, frame_indices=indices, manifest=json.dumps(manifest, sort_keys=True),
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_subparsers(dest="command", required=True)
    prepare = options.add_parser("prepare")
    prepare.add_argument("--emd", type=Path, required=True)
    prepare.add_argument("--calculation", type=Path, required=True)
    prepare.add_argument("--frames", type=int, default=20)
    prepare.add_argument("--iterations", type=int, default=500)
    capture = options.add_parser("capture")
    capture.add_argument("--calculation", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--stages", type=Path, required=True)
    capture.add_argument("--executable", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_wrapper(args.emd, args.calculation, args.frames, iterations=args.iterations)
    else:
        capture_wrapper(args.calculation, args.output, args.stages, args.executable)


if __name__ == "__main__":
    _main()
