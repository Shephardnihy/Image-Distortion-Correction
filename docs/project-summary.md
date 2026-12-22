# STEM image distortion correction | Project summary

21 December 2026

We tested how well repeated, same-direction STEM scans can recover a common specimen and frame-dependent motion. Dense registration gave the sharpest, most repeatable EuAl₄ lattice. A shared neural model with local refinement stabilized the CsV₃Sb₅ boundary most effectively in the full-stack study. For a simpler row model, linear drift plus sparse Fourier motion came close to the best held-out scores on both stacks.

## 1. Reference implementation and numerical checks

We compared a PyTorch/CUDA implementation of multiscale Berkels registration with C++ matchSeries. The workflow includes reference capture, frame fits, shared bias correction, reconstruction, field export and diagnostic notebooks.

- On 20 HAADF frames of 512 × 512 pixels, GPU runtime was 364 s versus 2,607 s for C++ (7.16×). Mean-image relative L2 error was 0.47%. All 20 displacement fields exceeded the provisional 0.1 px tolerance for 95th-percentile endpoint error.
- The original final shared update stalled at Float32 precision. A larger initial step improved isolated replays, but later stalls persisted. A full GPU repeat differed from the first by 0.0517 px mean endpoint distance. The wrapper forms its mean before the last shared correction.
- In separate 500-iteration-cap runs on the two examples, the median full-resolution frame solve reached 99% of its observed objective decrease after 21 updates on EuAl₄ and 16 on CsV₃Sb₅. The quarter-resolution CsV₃Sb₅ median took 59. These measure optimizer progress, not displacement accuracy.

[Performance investigation](../PERFORMANCE.md) · [Convergence figure](../data/dense_convergence/convergence.png) · [Per-solve results](../data/dense_convergence/summary.csv)

## 2. Displacement models and pilot tests

We benchmarked ten models including dense fields, rigid and affine scan lines, temporal B-splines, Fourier, temporal SIREN, spatial IDIR, temporal and spatial Gaussians, and a Fourier hybrid with line residuals.

A two-frame synthetic affine-line test reduced mean endpoint error from 1.202 px to 0.333 px with spatial IDIR, 0.336 with dense and 0.340 with affine lines. In a separate three-frame HAADF pilot, dense achieved the highest normalized cross-correlation (0.6820 from 0.5111), followed by temporal SIREN (0.6536). Short runs and one synthetic motion pattern limit generalization.

[All ten models, memory and runtime](displacement-models.md) · [Notebooks](../notebooks)

## 3. Full-stack specimen and motion studies

EuAl₄ has 29 prealigned 953 × 981 atomic-resolution frames. CsV₃Sb₅ has 24 morphology frames of 1024 × 1024 pixels with a specimen-to-vacuum boundary.

- Independent temporal SIREN barely changed CsV₃Sb₅ edge RMS (11.31 to 11.27 px). Edge-guided shifts reached 2.76 px at the fitting threshold but 9.36 at another. Shared horizontal neural bases improved the fit, with little benefit from doubling training to 1,200 steps.
- EuAl₄ benefited from adding vertical motion. Constant within-line motion slightly outscored linear and cubic variants on two strips. A strain penalty corrected early row reversals.
- We jointly learned a continuous specimen and per-frame translations and coefficients over slow and fast temporal bases. A shared horizontal scanner profile helped the left side of EuAl₄ and had little effect on CsV₃Sb₅. The learned specimen is a prediction. Corrected stacks resample measured pixels.
- Increasing slow/fast bases from 12/16 to 15/32 helped modestly. Raising the cutoff from 80 to 240 cycles/frame, patch supervision, and a neural image pyramid gave no consistent gains.
- Four separate refinements tested a band around 145 cycles/frame, cross-column spectral agreement, additional temporal smoothing and nine overlapping local windows. Targeting 145 did little. Temporal smoothing reduced spectral gains. Local refinement gave the best full-fit neural scores. Spectral refinement transferred slightly better on EuAl₄ strips withheld from refinement only. CsV₃Sb₅ local gains concentrated near the boundary and two interior strips worsened slightly.

### Full-stack scores with bilinear reconstruction

EuAl₄ uses filtered frame-versus-other-frames correlation in the central 900 × 900 region. CsV₃Sb₅ uses filtered odd/even means in the interior and temporal RMS intensity fluctuation at the boundary. Higher correlations and lower fluctuation are preferred.

| Method | EuAl₄ correlation | CsV₃Sb₅ interior | CsV₃Sb₅ boundary, counts |
|---|---:|---:|---:|
| Input | 0.6604 | 0.6433 | 1,264 |
| Joint neural model with shared profile | 0.8703 | 0.7337 | 583 |
| Expanded bases | 0.8716 | 0.7334 | 567 |
| Expanded + spectral | 0.8757 | 0.7421 | 513 |
| Expanded + local | 0.8759 | 0.7553 | 502 |
| Dense Berkels | 0.9647 | 0.6733 | 897 |

Dense EuAl₄ residual lattice motion fell from 1.508/1.423 to 0.121/0.095 px X/Y RMS. Translation and row motion accounted for 91.32% of squared displacement. The remaining fine 2D structure carried strong lattice peaks and rare local reversals. CsV₃Sb₅ dense shifts extended into low-texture vacuum. Changing to nearest-neighbor sampling reversed the interior ranking (dense 0.7788 versus local 0.7337), while local retained lower boundary fluctuation.

[Detailed study and figures](morning-2026-12-17.md) · [Residual experiments](residual-study.md) · [Interpolation audit](../data/interpolation_audit.csv)

## 4. Held-out row-motion experiments

These comparisons use a separate optimizer, cubic reconstruction and reserved columns. EuAl₄ was fitted on columns 20–659 and scored on 700–939. CsV₃Sb₅ was fitted on 500–1003 and scored on 100–459. Both scores compare filtered odd/even means. The metrics and regions differ from section 3.

| Row model | EuAl₄ | CsV₃Sb₅ |
|---|---:|---:|
| Input | 0.945404 | 0.629965 |
| X only, light Fourier sparsity | 0.965721 | 0.665111 |
| XY, four frequencies (1, 2, 4, 8) | 0.971869 | 0.697021 |
| XY, complete Fourier basis | 0.975416 | 0.725857 |
| XY, spline + light Fourier sparsity | 0.975418 | 0.747162 |
| XY, spline + strong Fourier sparsity | 0.974734 | 0.741472 |
| XY, linear drift + light Fourier sparsity | 0.975391 | 0.746741 |
| Linear + Fourier + db4, penalty 0.04 | 0.975393 | 0.741978 |
| Linear + Fourier + db4, penalty 0.10 | 0.975385 | 0.747091 |
| Linear + Fourier + db4, penalty 0.25 | 0.975391 | 0.746784 |

The X-only fit used coherent Fourier power and the XY fit used warped image disagreement. Differences between them reflect both changes. The row models use one shift per line. A constant term represents translation, and a linear term represents constant velocity.

- We tested all positive row-frequency bins through half the height (476 and 512). Group shrinkage selects frequencies across frames with frame-specific amplitudes and phases. Light sparsity (0.003) kept 248 and 324 bins with spline drift. Strong sparsity (0.01) kept 51 and 55 with small score reductions.
- Prominent light-sparsity bins included 6–7, 17 and 34–35 cycles/frame on EuAl₄ and 9, 12 and 31 on CsV₃Sb₅. A separate EuAl₄ phase diagnostic showed a feature near 145. Timing from a different recording cannot calibrate these stacks.
- Five Daubechies-4 detail levels used per-frame XY shrinkage, excluding the approximation and atoms crossing frame boundaries. At penalty 0.10 the transient component had RMS 0.033 and 0.416 px, with peaks 0.302 and 4.073 px. No tested setting improved on the prior spline + sparse Fourier split-half scores. All new fits preserved scan-line order.
- Small score differences lack independent replication. Overlapping bases can assign the same motion to different components. Neither an individual spectral peak nor a wavelet event identifies its physical cause.

[X-only scores](../data/row_fourier/scores.csv) · [XY spectra](../data/row_fourier/xy/comparison.png) · [Image crops](../data/row_fourier/xy/held_out_means.png) · [Wavelet maps](../data/row_fourier/db4/comparison.png) · [Wavelet scores](../data/row_fourier/db4/comparison.csv)

## 5. Decisions and remaining questions

Use dense EuAl₄ for visual alignment and compare against local neural refinement before measuring strain. Use local refinement for CsV₃Sb₅ boundary stability and check interior conclusions across interpolation methods. For a simple row model use linear drift plus sparse Fourier, reserving wavelets for suspected transients. These experiments did not change package defaults.

Unverified proposals include continuous-frequency refinement with calibrated pixel timing, a sparse temporal residual with total variation, explicit damped bursts and confidence weighting in vacuum. The most useful validation would inject known drift, vibrations, bursts and zero-motion controls into independent noisy images, then measure displacement error, strain, intensity bias and false transient detections. Distortion common to every frame remains ambiguous without independent information.
