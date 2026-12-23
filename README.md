# Image Distortion Correction

Register repeated atomic-resolution STEM scans of a static specimen acquired in the same scan direction. `JointRegistration` estimates one reconstruction and one dense Float32 displacement field per scan. Distortion shared by every scan can remain indistinguishable from specimen geometry.

## Benchmark and limitations

On 20 HAADF frames at 512 × 512, the RTX 4080 SUPER run took 364 s versus 2,607 s for matchSeries. The mean image passed the provisional comparison at 0.47% relative L2 error. All 20 fields exceeded the 0.1 px threshold for 95th-percentile endpoint error. The final shared correction stalled in the original GPU run. Validate displacement and strain measurements independently before quantitative use.

See the [performance report](PERFORMANCE.md) for timings, repeated runs and the Float32 line search investigation. The repository includes the source, notebooks, tests and compact profiling results. Experimental data, local environments and full calculation caches stay outside version control.

## Start the notebooks

Use Python 3.13 and uv. The Windows and Linux lock selects PyTorch 2.8.0 with CUDA 12.8. The CUDA workflow was exercised on an RTX 4080 SUPER with driver 610.88.

```powershell
uv sync --group notebooks
uv run --group notebooks jupyter lab
```

| Notebook | Purpose |
| --- | --- |
| [00 · Minimal example](notebooks/00_minimal.ipynb) | Register 20 HAADF frames, compare the means and inspect per-frame displacement maps without installing pyMatchSeries. Set `N = 3` for a shorter run. |
| [01 · Reference capture](notebooks/01_reference_capture.ipynb) | Prepare the exact TIFF and original EMD inputs, reuse a native calculation, and cache stage data and the wrapper mean. |
| [02 · GPU registration](notebooks/02_gpu_registration.ipynb) | Load or run PyTorch. Explore raw and warped frames, the reconstruction, valid coverage, comparable component maps, convergence, and Hann-windowed FFTs. |
| [03 · Numerical comparison](notebooks/03_numerical_comparison.ipynb) | Replay the reference sampler, freeze provisional limits, report image and field error, and plot the worst frames. |
| [07 · Compare stack models](notebooks/07_model_comparison.ipynb) | Choose from seven shortlisted models, inspect training curves and export corrected stacks and pull fields. |

Use the [model dictionary](src/image_distortion_correction/models.py) with the notebooks dependency group. Each call fits the supplied grayscale stack from scratch. The notebook defaults to SIREN. `MODEL_METHODS` keeps seven options based on the [stack comparisons](docs/project-summary.md) and [jitter study](docs/joint-jitter.md). Earlier experiments remain accessible through `ALL_MODEL_METHODS` in the same module. To compare three methods, set `selected = ["Berkels", "SIREN", "Joint + Wavelet"]` in section 2.

```python
from image_distortion_correction.models import MODEL_METHODS, fit_model

result = fit_model(stack, MODEL_METHODS["Joint + Wavelet"], preset="EuAl4")
corrected, fields = result.corrected, result.fields
```

For [progressive low-rank motion](docs/lowrank.md), use `fit_model(stack, "joint_lowrank", rank=32, steps=1500)`. The benchmark compares recovery of known motion, registration quality and runtime with the other three joint models.

Use `preset="CsV3Sb5"` for the morphology example or omit the preset to normalize other stacks by their mean and standard deviation. The catalog fits full images. The [original study scripts](https://github.com/Shephardnihy/Image-Distortion-Correction/tree/a74967f7782600d307c6084a9b75e2559751132a/tools) document the held-out columns and penalty sweeps.

The current benchmark selects the first 20 frames from the example HAADF stack. The original notebook lists this signal as `data[5]`. The current reader can order signals differently, so preparation checks the name, dimensions, and original intensities. Save the [example EMD](https://owncloud.gwdg.de/index.php/s/hb7QFFl2EswRpZA/download) as `data/example.emd`. Its SHA-256 is `fb678bf5249375545bf135e554d122026fd5c8f7d09a212d80e0a47879605961`.

Notebook 01 defaults to cached execution. Set `PREPARE_IF_MISSING` for input export and `RUN_CPP` for a fresh native run. The notebook records the native executable SHA-256, package version if available, and stage parameters. The workspace uses `match-series` 1.0.4 from conda-forge. The offline source inspection used pyMatchSeries revision `d0da569` and match-series revision `70dce669a351fd70c635fcb5c54f6027f9686b76`. [pyMatchSeries](https://codeberg.org/din14970/pyMatchSeries) · [match-series source](https://github.com/berkels/match-series/tree/70dce669a351fd70c635fcb5c54f6027f9686b76)

For a fresh reference environment, point `WRAPPER_PYTHON` and `EXECUTABLE` in notebook 01 at the isolated Python interpreter and native binary. These are the Windows paths used in this workspace. [conda-forge package](https://anaconda.org/conda-forge/match-series)

```powershell
git clone https://codeberg.org/din14970/pyMatchSeries.git .references/pyMatchSeries
git -C .references/pyMatchSeries checkout d0da569f3d39e26e5bc6459f4e98e85a9a26ffd4
conda create --prefix .references/match-env --override-channels -c conda-forge match-series=1.0.4
uv venv --python 3.12 .references/wrapper-env
uv pip install --python .references/wrapper-env/Scripts/python.exe "numpy<2" "hyperspy>=2" sparse h5py .references/pyMatchSeries
```

With a prepared calculation, use the same benchmark entry point from PowerShell.

```powershell
uv run --group notebooks python -m image_distortion_correction.workflow --weak-gradient --reference-schedule --output data/gpu20_final.npz
```

The CLI displays progress on stderr, leaving stdout available for the JSON manifest. The live line shows completed steps, stage, elapsed minutes and seconds, frame numbers, resolution and iterations. Steps have different costs, so the percentage measures completed work units rather than elapsed time. With redirected stderr, the default `--progress auto` prints milestones. Use `--progress always` for every level in logs or `--progress never` to silence the monitor.

Adjust the notebook frame count and use a new calculation and output path for a different selection. The upstream 50-frame selection is also supported. `data/` holds local inputs, results, and generated diagnostics.

## Use the package

```python
import torch
from image_distortion_correction import JointRegistration

frames = torch.as_tensor(stack, dtype=torch.float32)[:, None]
result = JointRegistration(device="cuda").fit(frames, return_aligned=True)
print(result.reconstruction.shape, result.displacements.shape)
```

The input shape is `[N, 1, H, W]`. The reconstruction has shape `[1, 1, H, W]` and the fields have shape `[N, 2, H, W]`. Offsets are pull maps from a target pixel to the sampled input location. Channel order is `(dx, dy)` in pixels. `compose(a, b)` means `a(b(x))`, so an existing absolute field followed in its domain by a predicted residual is stored as `compose(existing, predicted)`. A predictor accepts `(target, frames, existing)` and requires explicit `absolute` or `residual` mode.

The registration starts with adjacent scans, accumulates their maps in frame order, and refines against a common target. It estimates one common correction by minimizing the composed displacement magnitude. The median target and shared correction enter the next registration stage. The default benchmark weights are 20, 2, and 2. The continuous objective combines negative normalized cross-correlation and the integrated squared displacement gradient. The package default uses valid-overlap NCC. [Berkels and Liebscher paper](https://arxiv.org/abs/1901.01709)

The C++ comparison profile uses the source's clamped, full-field, finite-element NCC and exact bilinear Dirichlet stencil. The weak-form registration derivative uses PyTorch autograd at the source's 2×2 Gauss points. The optional reference schedule uses nonlinear conjugate gradients, Armijo search, and a multigrid heat-smoothing cycle. PyTorch computes the estimates and validation in Float32. C++ exports native Float64 displacement fields.

The benchmark measures the mean from `pyMatchSeries.get_deformed_images()`. This samples original intensities with SciPy's nearest-neighbor convention and includes zero padding in the mean. Cached normalized fields are multiplied by `max(H, W) - 1`. The separate C++ stage mean, median, counts, and `reduceDef` remain available as diagnostics. The returned `raw_fields` feed the wrapper-style reconstruction, and `bias_corrected_fields` shows `raw ∘ shared` for inspection.

Adjacent and direct pair fits batch independently where allowed. Sequential refinement uses the preceding refined result as its starting map. Shared-map gradients accumulate in chunks. Stage medians use exact middle order statistics within each spatial tile. Output archives include level diagnostics, coverage, raw and shared fields, aligned frames, and stage checkpoints. The Fourier archive saves the unlogged magnitude arrays and frequency axes.

The full and central 128 × 128 FFT panels share a log₁₀ magnitude scale. The lower limit is the pooled 30th percentile across both full spectra. The upper limit is 0.08 log₁₀ units above the highest value, giving roughly 20% magnitude headroom.

## Fit scan displacement models

```python
from image_distortion_correction import DisplacementConfig, JointRegistration, RasterTiming, RegistrationConfig

model = DisplacementConfig(
    model="temporal_fourier",
    timing=RasterTiming(dwell=2e-6, flyback=100e-6),
    vibration_frequencies=(60.0, 120.0),
)
result = JointRegistration(
    RegistrationConfig(displacement=model, accumulate=False), device="cuda",
).fit(frames)
```

The model parameters start fresh for each stack and are fitted from image agreement. Each pairwise solve fits its own coefficients and carries them across pyramid levels. The solver samples the model as a pull field and uses the same NCC, overlap check, Dirichlet energy, target updates, and shared bias correction as the dense solver. With adjacent accumulation or predictor initialization, the model contributes an additive offset to the initialized pull field on the target lattice. The C++ reference multigrid gradient smoother applies to dense solves, including the shared correction. Parameterized solves use conjugate gradients with parameter-space scaling and Armijo search.

| Model | Fitted representation |
| --- | --- |
| `dense` | Two offsets per pixel on the current grid. This is the default. |
| `rigid_line` | One x/y translation per raster row. |
| `affine_line` | One x/y translation and one x/y slope across each raster row. |
| `temporal_bspline` | Open uniform cubic B-spline in raster time. |
| `temporal_fourier` | Cubic B-spline plus sine and cosine amplitudes at specified frequencies. |
| `temporal_siren` | Sine-activated coordinate network taking raster time. |
| `spatial_idir` | IDIR-style sine-activated coordinate network taking normalized x/y. |
| `temporal_gaussian` | Normalized Gaussian basis with fitted amplitudes, centers, and log widths. |
| `spatial_gaussian` | GaussianDIR-style displacement blend on a regular x/y lattice, with fixed centers and widths and fitted amplitudes. |
| `hybrid` | Spline and Fourier components plus a penalized per-line translation or dense residual. Set `hybrid_residual="dense"` for the latter. |

Temporal models assume a forward raster. With timing metadata, each sample has time `y * (W * dwell + flyback) + x * dwell`. Without metadata the solver uses normalized raster time over the first through last acquired pixel. Explicit vibration frequencies are in Hz with timing metadata and cycles per raster without it. The default frequency bank uses 1, 2, 4, and 8 cycles per raster. Gaussian widths start at `gaussian_width` center spacings. The temporal Gaussian model computes its basis in blocks to limit working memory.

Each level reports `parameters_per_frame` for the solve, excluding any initialized base field. The result reports synchronized elapsed time and peak CUDA allocation.

## Validation

```powershell
uv run pytest -q
```

Compare the model families with a known synthetic affine-per-line distortion or the local three-frame STEM pilot cache.

```powershell
uv run python tools/benchmark_displacement_models.py --iterations 40
uv run python tools/benchmark_displacement_models.py --inputs data/pilot_inputs.npz --iterations 12
```

Both runs use two pyramid levels, a fixed first reference, and direct fits. Bias reduction and target updates are available through the registration configuration. The synthetic run reports endpoint error against the known field. The pilot run reports image agreement and coverage because the real displacement is unknown. See [the displacement model comparison](docs/displacement-models.md) for timings, peak memory, and fit metrics.

Notebook 03 checks the native SciPy replay against the wrapper and audits the Float32 nearest-neighbor replay before assessing estimated fields. It reports full-image and interior relative L2, mean and 95th percentile endpoint error for each frame, signed axis errors, and edge coverage. A comparison passes when the image and every corresponding field pass the frozen limits.

The three-frame repeatability pilot used the 512 × 512 HAADF frames and identical C++ settings for both runs. Agreement limits from controlled signed 0.1-pixel shifts are provisional engineering limits. The calibration archive records the exact reference hash, mask, repeat runs, perturbations, and measured metric limits. Independent calibration is required to determine tolerable atomic-position and strain error.

The timing report uses the native CLI's wall clock and the synchronized PyTorch wall clock, including saved stage checkpoints. Peak allocation is reported by the PyTorch CUDA allocator. Benchmarks with different frame counts or settings have distinct caches.

In the full-resolution three-frame pilot, C++ took 193.39 seconds and the source-aligned GPU configuration took 43.04 seconds with 253.2 MiB peak allocation. The reconstruction's relative L2 error was 0.999%. Per-frame mean endpoint errors were 0.049–0.080 pixels and 95th percentiles were 0.216–0.365 pixels. The pilot met the provisional image limit and exceeded the field percentile limit.
