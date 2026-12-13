# GPU registration performance and convergence

20 HAADF frames, 512 × 512, RTX 4080 SUPER, PyTorch 2.8.0+cu128, Float32. The original C++ run took 2,607.38 s and the original GPU run took 364.38 s (7.16×). A separate GPU profile took 302.73 s. These are measurements of two implementations with different stopping behavior. The profile does not supersede the original accuracy benchmark.

![Runtime by task and operation](docs/benchmark/runtime.png)

## What happened in stage 3

The original GPU run attempted the shared correction but accepted no update. The saved map was exactly zero. On the same input fields, two isolated replays stopped after the first iteration in 0.103 s each. The predicted decrease at a unit step was 9.58 × 10⁻¹², less than one Float32 increment at the current objective (1.46 × 10⁻¹¹). The measured objective rose by one increment. Once the first trial fails, the line search only shrinks the step. A step of 4 already produced a measurable decrease.

Changing only the initial step to 16,384 in isolated probes produced a mean correction of 0.104 px in 2.67–2.72 s. The mean distance to the C++ correction dropped from 0.107 to 0.026 px. Both probes still ended in a line-search stall after more than 100 iterations. This is evidence of a step-scale and resolution problem, not a recommendation to hard-code a step.

The Python wrapper mean uses the individual maps before the final shared correction. That final stall affects the reported shared map, the corrected coordinate system and the internal stage target. It cannot explain discrepancies in the final wrapper mean. Earlier shared maps affect subsequent targets and can change the saved individual fields.

The complete GPU replay followed a different path. Its final shared solve ran 101 iterations before stalling. The original and repeat GPU outputs differed by 0.0517 px mean endpoint distance and 0.500% relative image L2. The cause of this run-to-run variation is not isolated. Measure repeatability before accepting optimizations.

## Stage timings in seconds

| Stage | C++ frame fits | C++ shared | C++ averaging | GPU frame fits | GPU shared |
|---|---:|---:|---:|---:|---:|
| 1 | 611.5 | 99.5 | 5.1 | 102.9 | 0.75 |
| 2 | 516.3 | 470.7 | 3.9 | 97.5 | 2.70 |
| 3 | 472.4 | 422.3 | 3.9 | 94.9 | 2.53 |
| Total | 1,600.2 | 992.5 | 12.9 | 295.2 | 5.98 |

Frame fitting alone was approximately **5.42× faster** in the profiled GPU run. C++ intervals are estimates from the stage parameter dump, last level-9 energy file, last shared field and saved average. They include intervening I/O. GPU intervals are synchronized around solver calls. Other GPU work took 1.51 s, including 0.60 s for map composition, 0.21 s for stage reconstructions and 0.12 s for writing checkpoints. Final archive creation is outside the fit timer.

## Optimization priorities

1. **Protect convergence first.** When the predicted change approaches the energy's floating-point spacing, probe a larger bracket in a descent direction and assess the change using a stable reduction of per-sample differences. Retain overlap and sufficient-decrease checks. Flag a nonzero gradient with zero accepted updates. Test the saved failing case, repeat full runs and recheck all field and image limits.
2. **Cache invariant target statistics.** Trial losses cost 136.3 s (45.0%). The fixed target's centered intensities and mass-weighted norm can be reused per level in the full-domain NCC path. The overlap-masked path requires separate handling because its mask changes. Reuse the warp and normalization when computing the weak gradient too.
3. **Replay fixed-shape work using CUDA Graphs.** Start with the smoothing cycle and cached trial loss. Keep mutable fields and smoothing widths in input buffers. Leave the data-dependent optimizer outside capture. Validate batched results, edge cases, memory and end-to-end timing.
4. **Measure synchronization and rejected steps.** There were 80,644 trial calls for 14,284 gradient calls. Adjacent pairs averaged 14.65 trials per batched gradient. Examine inactive lanes, repeated retries and device-to-host history transfers. Defer logging to level boundaries where possible. The 47.7 s residual includes control flow, vector updates, synchronization and profiler costs. It is not all recoverable.

Sequential refinement took 242.4 s (80.1%). Adjacent pairs took 40.6 s, initial alignment 12.3 s and shared correction 6.0 s. Within those same tasks, trials took 136.3 s, loss plus gradient 67.8 s, smoothing 49.4 s and residual work 47.7 s. Avoid adding the two breakdowns together. Resolutions 128, 256 and 512 consumed 17.2, 103.7 and 180.3 solver seconds respectively.

## Isolated measurements

Median milliseconds per call over five sets of 40 after warm-up, one frame at a time. Three test inputs per resolution produced identical trial losses, validity decisions and smoothing results. These measurements exclude graph capture and adaptive control flow. No whole-solver improvement has been claimed.

| Size | Trial | Cached trial | Cached + graph | Smoothing | Graph smoothing |
|---|---:|---:|---:|---:|---:|
| 256² | 1.554 | 1.028 | 0.173 | 3.097 | 0.361 |
| 512² | 1.718 | 1.151 | 0.226 | 3.660 | 0.468 |

## Reproduction

Run the following from the project root with the saved 20-frame caches. The profiler overwrites only its own results in `data/profile20`. It instruments the solver in a separate Python process. CUDA event intervals include gaps between launches. The saved C++ timestamps must be preserved for the interval estimates.

```powershell
.venv/Scripts/python.exe tools/profile_registration.py
.venv/Scripts/python.exe tools/summarize_profile.py
.venv/Scripts/python.exe tools/probe_bias_step.py
.venv/Scripts/python.exe tools/benchmark_primitives.py
```

[Per-solve timings](docs/benchmark/solves.csv) · [Summary](docs/benchmark/summary.json) · [Bias probes](docs/benchmark/bias_probe.json) · [Step sweep](docs/benchmark/step_sweep.txt) · [Microbenchmarks](docs/benchmark/microbench_ms.json)
