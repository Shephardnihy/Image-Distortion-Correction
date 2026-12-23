# STEM displacement benchmark

The [recipe](../configs/simulation.json) defines one pair of ideal HAADF references. The simulator samples the same pair for every motion trajectory, crystal angle and dose. It applies Poisson noise only after distorting the sampling grid. Model fitting never receives the known motion.

## Setup and checks

Use Python 3.13 from the repository root. The GPU dependency group targets a local CUDA 13 toolkit for CuPy. The registration package continues to use the existing PyTorch build. For CPU references omit the simulation-gpu group and select cpu instead of gpu in the patch check and cpu instead of cuda in the benchmark.

```powershell
uv sync --group notebooks --group simulation --group simulation-gpu
.venv/Scripts/python -m pytest -q
.venv/Scripts/python tools/benchmark_simulation.py plan
.venv/Scripts/python tools/check_simulation_references.py --device gpu --root data/simulation/finite_patch
.venv/Scripts/python tools/smoke_simulation.py
```

The smoke command uses artificial periodic patterns, three 192² frames and abbreviated optimizer schedules. Its 14 fits verify the software path only. Use a new --root for a changed recipe or code revision. To inspect this fixture in notebooks set STEM_RUN to data/simulation-smoke before launching Jupyter.

## Physical settings

Both specimens use 200 kV, a 25 mrad aperture, zero defocus and spherical aberration, 60–200 mrad HAADF and finite projection of the Lobato potential. Keep specimen geometry fixed. No beam damage is simulated. The zero-angle x axis is the first lattice vector. Positive rotations turn toward increasing image row.

- STO [001] uses 26 cubic cells of 3.905 Å (10.153 nm) and 52 slices of 1.9525 Å. The first plane is SrO and the last is TiO₂. The isotropic displacements use the square roots of the 296 K experimental mean-square displacements in [Table I, Phys. Rev. B 111, 054119](https://juser.fz-juelich.de/record/1040927/files/PhysRevB.111.054119.pdf) as a 300 K approximation.
- Monolayer hBN [0001] uses a 2.504 Å basal lattice constant and one 6 Å slice. The 6 Å cell height includes vacuum. The B and N displacements are estimates from an isotropic Debye model at 300 K with an effective [1900 K Debye temperature](https://archiv.ub.uni-heidelberg.de/volltextserver/10388/1/Dissertation_Robert_Klein.pdf). This is a bulk-based approximation that omits anisotropic membrane motion.
- Average 16 independently seeded [frozen phonon configurations](https://abtem.github.io/doc/user_guide/walkthrough/frozen_phonons.html). The 2 Å patch check compares 16 with 32 configurations, then refines the potential grid alone and both grids together. Inspect convergence.json. The peak shift measures the difference between discrete maxima on that patch. Use a larger area to assess atomic precision.

## Three sampling grids

1. The potential grid uses at most 0.038 Å spacing and includes whole crystal repeats beyond the crop. With the supplied settings the abTEM cutoffs exceed 220 mrad. A finer check uses 0.032 Å.
2. The scan uses [the probe aperture Nyquist sampling](https://abtem.github.io/doc/user_guide/walkthrough/scan_and_detect.html). Round up the number of positions to cover exactly 160 Å. For the default optics the scan is 638² with 0.250784 Å pitch. Cache 32² blocks of distinct scan positions on the same complete specimen. Restarting reuses completed blocks. The full field is computationally expensive even on GPU.
3. Store the native detector probabilities and interpolate each clean reference to reference_size (2048 by default, or 1024) with a centered cubic spline. The 10 nm output always uses size (1024 by default), or 9.765625 pm per pixel. Motion and inverse crystal rotation share one interpolation. A trajectory that would leave the valid interpolation region is redrawn for every condition together.

## Production stages

```powershell
.venv/Scripts/python tools/benchmark_simulation.py measure
.venv/Scripts/python tools/benchmark_simulation.py postprocess
.venv/Scripts/python tools/benchmark_simulation.py check
.venv/Scripts/python tools/benchmark_simulation.py pilot
.venv/Scripts/python tools/benchmark_simulation.py expand
.venv/Scripts/python tools/benchmark_simulation.py report
```

The measure stage writes native HAADF abTEM Images to references/STO.zarr.zip and references/hBN.zarr.zip. Each file stores the averaged native probabilities in abTEM (x, y) order with sampling, scan origin, probe, detector, specimen, seed and checksum metadata. The postprocess stage opens each archive with abtem.from_zarr, computes the array, verifies the recipe and checksum, converts to (row, column) order and interpolates. It writes derived .npy and .json files. Running references performs both steps, including the disk reload.

To change resolution before fitting, change reference_size and repeat postprocess. This keeps the native measurement intact. For a separate fitting study, copy the two archives to the new root's references directory and run postprocess there. Use a new measurement directory for changes to the microscope or specimen.

Use --root and --config consistently through all stages. The check stage exercises a 45° STO stack and low-dose 30° hBN stack. Review runtime, GPU memory, coverage, patch sensitivity and error records before scaling. The pilot includes both check stacks. Expansion adds four seeds after pilot validation. The full study contains 21,840 fits including stationary controls. Use --limit N to run at most N additional stacks. Run one writer per output directory.

The run manifest records software, hardware, recipe and hashes. Each method writes a checkpoint before the next fit. On restart the runner skips finished cases, recovers pending fields and rejects incompatible inputs. Failed fits remain visible. Out-of-memory errors stop the job. Use a fresh root for changed inputs. Store dense fields only for check cases by default. Data under data/ stays outside Git.

## Reading displacement results

The 20-frame raster includes 100 µs after each row and no additional interframe gap. Each stack lasts 23.01952 s. The simulated field u and the estimated pull field p are in (dx, dy) pixel order. Evaluate p(x) + u(x + p(x)) with the same bilinear sampler across models. Exclude invalid samples and report coverage. Relative errors remove the temporal mean vector at each pixel. Absolute errors retain it. The current SIREN wrapper uses normalized raster time without the physical flyback term.

Per-frame scores are in results/*/scores.json. The CSV pools RMSE over frames and averages other frame summaries, including frame percentiles. Notebook 08 replays a saved case and checks input hashes. Notebook 09 compares errors, seed spread and failure counts without fitting. Set STEM_RUN to the chosen run directory. Keep single-seed results labeled preliminary.
