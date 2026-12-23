# Joint low-rank registration

**Use low rank for fast exploratory alignment and testing fine row motion.** In two seeded tests it retained substantially more high-frequency signal than the existing joint fits. Local refinement gave the strongest experimental registration on both stacks. Spectral refinement was more conservative on stationary and weak-signal data.

```python
from image_distortion_correction.models import fit_model

result = fit_model(stack, "joint_lowrank", device="cuda", rank=32, steps=1500)
corrected, offsets = result.corrected, result.fields
```

Use an unnormalized float or integer stack shaped [frame, row, column]. For the two study files use the corresponding EuAl4 or CsV3Sb5 preset. The default auto preset scales by the stack mean and standard deviation. The minimum size is 161 × 96 with two frames. The returned offsets are in pixels, ordered [frame, component, row, column]. Sample at (x + dx, y + dy) with bilinear interpolation and zero outside the input. The registration model uses no reference positions, injected frequencies or known specimen.

## Experimental results

One full fit per stack and method on an RTX 4080 SUPER, PyTorch 2.8.0+cu128. Wall time includes training, inversion, correction and transfer to NumPy, excludes TIFF I/O, scoring and CUDA warm-up. These are single-run measurements using each method's own default budget. Absolute times and small differences should be rechecked on the target machine.

| EuAl₄, 29 × 953 × 981 | Correlation ↑ | X RMS px ↓ | Y RMS px ↓ | Seconds ↓ | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|
| Input | .6604 | 1.508 | 1.423 | | |
| Local | .8759 | .250 | .215 | 16.45 | 256 |
| Spectral | .8757 | .261 | .225 | 13.18 | 256 |
| Wavelet | .8748 | .269 | .232 | 12.62 | 457 |
| Low rank | .8746 | .316 | .223 | 6.93 | 600 |

| CsV₃Sb₅, 24 × 1024 × 1024 | Interior correlation ↑ | Boundary RMS counts ↓ | Seconds ↓ | Peak GPU MiB |
|---|---:|---:|---:|---:|
| Input | .6433 | 1264 | | |
| Local | .7553 | 502 | 20.84 | 248 |
| Spectral | .7421 | 513 | 17.54 | 248 |
| Wavelet | .7340 | 564 | 18.14 | 412 |
| Low rank | .6790 | 553 | 6.89 | 597 |

[Scoring implementation](../tools/benchmark_lowrank.py) uses filtered leave-one-out correlation and residual lattice displacement from two Bragg phases for EuAl₄. CsV₃Sb₅ uses filtered odd/even interior means and temporal intensity fluctuation at the boundary. These are consistency measures. The true specimen and displacement are unknown. Peak memory is PyTorch's maximum allocated GPU memory during each fit, including dense export. Local and spectral use 1,200 base updates on EuAl₄ and 1,800 on CsV₃Sb₅. Wavelet adds two stages of 180 updates. Low rank uses 1,500 updates on both.

## Recoverable row frequencies

![Frequency response of the four models](benchmark/lowrank_response.png)

Each curve averages two independent synthetic runs. Shading spans their two gains. The 12 frequencies are 1, 8, 32, 64, 80, 96, 145, 200, 280, 360, 440 and 495 cycles per 991-row scan. Both X and Y describe motion varying **along rows of the acquisition in scan order**. Neither panel measures a sweep across the fast-scan coordinate.

A bin passes when the norm of the complex Fourier coefficient error across the six affected frames divided by the true coefficient norm stays within the stated tolerance. The table gives the last tested bin before the first failure, requiring every lower tested bin to pass in both seeds. These thresholds are descriptive. The gaps between bins remain untested.

| Method | 25% error X / Y | 50% error X / Y | 25% error X / Y, noisy case |
|---|---:|---:|---:|
| Local | 64 / 64 | 80 / 80 | 64 / 64 |
| Spectral | 80 / 80 | 80 / 96 | 64 / 64 |
| Wavelet | 64 / 64 | 80 / 80 | 64 / 64 |
| Low rank | 145 / 200 | 495 / 495 | 80 / 96 |

At 495 cycles/frame low rank retained about 61% of the horizontal and 70% of the vertical amplitude on average. A visible response at Nyquist does not imply accurate recovery there. Gain is the magnitude of the complex least-squares projection of estimated coefficients onto truth. The phase of that projection and the relative error are saved per frequency. Phase is undefined for zero response.

## Error against known displacements

RMS endpoint error in pixels includes both components and excludes a 10-pixel border. Lower is better.

| Injection | Input | Local | Spectral | Wavelet | Low rank |
|---|---:|---:|---:|---:|---:|
| 12 tones | .1833 | .1408 | .1223 | .1323 | .0607 |
| 12 tones, independent repeat | .1831 | .1386 | .1214 | .1250 | .0559 |
| Weaker tones, higher noise | .1166 | .1078 | .0897 | .0960 | .1224 |
| Stationary | .0000 | .0227 | .0129 | .0132 | .0404 |
| Smooth random 2D | .5405 | .4459 | .4971 | .4974 | .1719 |
| 5 px at 8 cycles/frame | 3.5317 | .0248 | .0199 | .0260 | .0990 |

A higher image correlation can conceal displacement error. In the weak-signal test low rank gave the highest odd/even image correlation but exceeded the input displacement error. Avoid interpreting small fitted motions as physical strain without independent validation.

The generator uses 12 frames of 991 × 224 pixels and an analytic sum of 20 randomly oriented sinusoids. Opposite motion pairs enforce zero common forward displacement. Six frames have X motion and six have Y motion for row tests. Each tone has 0.08 px peak amplitude with Gaussian noise of 0.15 specimen standard deviations. The weak test changes both to 0.05 px and 0.40. A separate test uses random fields smoothed with 16-row and 12-column Gaussian widths, scaled to 0.4 px standard deviation per component. The other controls have no displacement or one 5 px tone. Exact row inversion or iterated 2D inversion gives the reference pull map. Spectra use column means excluding ten columns per side, retaining all rows. The row tests favor separable fields. The independent repeat uses a new specimen, phases and noise after tuning. The development cases and real stacks informed regularization choices. The experiments do not establish universal bandwidth or absolute calibration.

## Implementation

[Low-rank fitter](../src/image_distortion_correction/lowrank.py) learns a pair of 1D factor matrices per frame and XY component. The observed-to-specimen displacement is their matrix product minus the pixelwise mean across frames. Rank caps each product before centering. Centering, inversion and interpolation can increase the rank of exported fields. A shared three-layer, width-128 sine network predicts intensities at displaced coordinates.

| Updates | Factor sampling | Maximum rank |
|---|---|---:|
| 1–100 | Specimen warm-up with motion frozen | 4 |
| 101–300 | 1/16 | 4 |
| 301–600 | 1/4 | 8 |
| 601–1,000 | Native | 16 |
| 1,001–1,500 | Native | 32 |

The schedule scales with steps. A smaller rank caps every stage. Above 16 the requested final rank applies in the last stage. Adam retains specimen state and restarts motion at each expansion. Linear interpolation transfers existing factors. New terms start with one zero factor. Full-resolution samples at common locations across frames allow exact centering with approximately 32,768 intensity samples per update.

The total loss combines normalized data MSE, a Charbonnier spatial gradient penalty, hinge penalties on Jacobian determinants below 0.65 and component slopes above 0.3 in magnitude, displacement power and factor power. The first two factors start near constant along one direction and receive 2.5% of the remaining factors' shrinkage. The morphology preset adjusts motion learning rate and regularization. An initial unregularized-factor pilot exhibited isolated folds and excess false motion. The final solver checks all four corners of every bilinear cell, rejects folds, and requires inverse residual below 0.0005 px before returning. The corrected stack samples the original data once. The seven curves contain total loss and its six terms before multiplication by their loss weights.

## Reproduction

From the repository root, with the two example TIFFs under data and the notebooks dependency group installed, run

```powershell
python tools/benchmark_lowrank.py
python tools/summarize_lowrank.py
```

[Full scores](benchmark/lowrank_scores.csv) · [Per-frequency gains, phases and errors](benchmark/lowrank_frequency.csv) · [Benchmark source](../tools/benchmark_lowrank.py)

The timing tables use experimental fits run without concurrent benchmark jobs. Some synthetic tests overlapped development runs, so the summary excludes synthetic timings. GPU reductions may produce small run-to-run differences.
