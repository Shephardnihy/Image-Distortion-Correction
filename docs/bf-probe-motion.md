# Can bright-field texture locate the probe?

**Yes for relative motion, especially between scan lines.** On the EuAl₄ scan, a bright-field-only estimate cut position disagreement with three saved fits roughly in half. Use it to initialize the positions and allow further refinement. Resolving every fine fast-scan fluctuation remains uncertain.

![Probe footprints and the corresponding shift of a fixed feature](../figures/bf_probe_motion.png)

## What moves

[Hurst et al. (2010), §3 and Figs. 3–4](https://doi.org/10.1088/1742-6596/241/1/012004) directly correlated shadow images after suppressing the bright disc background. [Chen et al. (2020), Fig. 1](https://www.nature.com/articles/s41467-020-16688-6) show the shadow contrast for defocused atomic-resolution electron ptychography. [The 2023 cryogenic ptychography study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10212999/) describes cross-correlation for initialization followed by iterative refinement.

For a thin specimen in the defocus-dominated shadow limit, let **R** be the beam center relative to the specimen, **θ** the detector angle in specimen axes, and *z* the signed distance from the crossover to the specimen. In this convention a ray reaches **x** = **R** + *z***θ**. Holding a feature at **x** fixed gives

$$
\Delta\boldsymbol\theta \simeq -\Delta\mathbf R / z .
$$

The apparent shift reverses across focus. The aperture edge stays fixed under ideal scanning. Scan-dependent beam tilt or imperfect de-scan can also move the edge, so check this separately. The relation describes local texture and need not hold for the whole coherent diffraction pattern. A thick crystal mixes depths, and scattering, aberrations and partial coherence can change contrast as the probe moves. A blank field gives no position information, a single stripe constrains one component, and a repeating lattice can create competing peaks. Both directional gradients and overlapping, identifiable features matter.

## Test on dataset 12

The sibling project’s `EuAl4_phase05_200.yml` specifies 200 kV, 26.8 mrad, −100 Å initial defocus, 0.0297 Å⁻¹ per pixel and a 0.499 Å step. The nominal thin-plane prediction at |z| = 100 Å is 6.7 detector pixels per step using λ ≈ 0.0251 Å. The mean measured vectors in (detector column, flipped row) are **(−1.62, +1.04)** and **(−1.36, −1.87)** pixels for fast and slow steps. Their lengths are 1.93 and 2.31 pixels. This mismatch makes the initial defocus an unreliable conversion factor. It does not by itself measure thickness or prove a particular source of error. Even the empirical scaling gives just 0.19–0.23 pixel for a 5 pm displacement.

1. Read the 10,000 raw 128 × 128 frames, flip detector rows as in the recipe, divide each pixel by its scan average, then smooth with a 1.25-pixel Gaussian. Use a central patch with full weight to radius 21 pixels, tapering to zero at 26. The nominal disc radius is about 36 pixels.
2. Compute normalized cross-correlation in both directions for all 19,800 nearest-neighbor pairs at offsets within ±6 pixels per axis. Average the forward and reversed scores and fit the peak with a local quadratic. All fast steps and 9,886 of 9,900 slow steps passed. Pair statistics omit rejected steps. For the position fit only, fill them with the mean displacement for that row transition.
3. Use the two mean motion vectors as rows of a matrix B. Convert each measured row vector **s** into a step in scan axes through 0.499 **s** B⁻¹ in Å. Subtract the nominal step to get **d**. This absorbs global scale, rotation and shear. Absolute translation and global affine distortion cannot be recovered this way. Beam motion and opposite sample motion are indistinguishable.
4. Fit one displacement **u** at every point using both scan directions at once. A discrete cosine transform solves the least-squares problem with free boundaries and zero mean correction.

$$
\min_{\mathbf u}\;\sum_{i\to j}\|\mathbf u_j-\mathbf u_i-\mathbf d_{ij}\|^2 + 0.1\sum_i\|\mathbf u_i\|^2 .
$$

The second term limits accumulated drift and can suppress true long-wavelength motion. The weight was chosen after exploring several values against the saved fits. These are exploratory results. The estimator reads only diffraction data and fixed settings.

## Checks

Odd and even columns give row-mean step deviations that differ by **1.27 pm RMS** per component (x correlation 0.979, y correlation 0.997). They share a global calibration. Around a single grid square the four measured steps fail to close by **9.07 pm RMS** per component. This indicates local inconsistency even when averaged row motion is highly repeatable.

![Measured correlation peaks, average row steps and position maps](../figures/bf_eual4_check.png)

Each entry below gives **nominal grid → BF estimate**, in pm RMS per coordinate compared with a saved iteration-200 reconstruction. For each fit, add crop anchors and fractional shifts, convert to Å, match mean steps to the same nominal axes and remove translation. The first three rows compare relative steps before the global fit. The last two compare positions.

| Quantity | 30 slices | 35 slices, padded | 70 slices |
|---|---:|---:|---:|
| Individual fast step | 6.46 → 6.12 | 5.88 → 6.41 | 6.31 → 6.07 |
| Individual slow step | 20.84 → 7.83 | 19.15 → 8.76 | 20.69 → 7.74 |
| Mean step between rows | 11.97 → 1.38 | 10.98 → 2.32 | 11.92 → 1.37 |
| Positions, no grid penalty | 13.87 → 10.84 | 12.34 → 11.82 | 13.64 → 10.98 |
| Positions, grid penalty 0.1 | 13.87 → 6.78 | 12.34 → 6.47 | 13.64 → 6.43 |

The fits use the same scan and differ among themselves by 1.76–3.02 pm per coordinate. Agreement cannot establish absolute accuracy. A calibrated repeat scan or forward simulation with imposed displacements would test accuracy independently. No new ptychographic reconstruction was run.

## Virtual bright-field validation

![Central BF comparison with a wrong-position control](../figures/bf_validation.png)

For each frame, average raw counts over a fixed aperture. The [registration-region comparison](../figures/bf_registration_region.png) uses the same taper as the correlation template. The small central aperture gives stronger lattice contrast. Regrid the measured scalar values from their estimated locations by piecewise linear interpolation on a triangulation, cropping two boundary pixels on each side. For the control, roll the displacement field by 37 rows before the identical interpolation. The ROI and display scale stay fixed across methods.

| Detector and coordinates | Raw intensity prediction R² | Vertical streak / lattice peak power | Lattice power retained |
|---|---:|---:|---:|
| Central radius 4, nominal | 0.844 | 5.01% | 100% |
| Central radius 4, corrected | 0.937 | 0.58% | 88.7% |
| Central radius 4, wrong-row control | 0.735 | 6.84% | 79.0% |
| Central radius 4, excluded during motion estimation | 0.927 | 0.70% | 92.5% |
| Registration taper, nominal | 0.597 | 6.93% | 100% |
| Registration taper, corrected | 0.640 | 2.27% | 80.5% |

**Before interpolation**, fit a constant and sine/cosine pairs at two dominant reciprocal-lattice vectors, their sum and their difference. Hold out every fourth scan line in turn. Refine the frequencies on nominal training rows, share them across methods, fit amplitudes at each candidate set of coordinates and predict the original intensities on held-out rows. Only the intensity model holds out rows. In the stronger central-detector test, exclude all 52 central pixels from the motion estimator by replacing them with a constant before normalization and smoothing. This checks whether other detector pixels predict the central image. It still uses the same exposures.

**After interpolation**, compute a Hann-windowed FFT of the 96 × 96 interior. Sum power within 0.035 cycles per step of the eight signed peaks. Compare it with power at absolute vertical frequencies above 0.28 cycles per step within 0.025 horizontally of a peak column. The latter includes noise and possible higher harmonics. Interpolation attenuates some lattice power. The raw prediction score and wrong-row control help separate genuine improvement from smoothing. These scores do not measure absolute position error.

## Optical flow and multi-channel refinement

![Comparison of optical flow variants and cross-correlation](../figures/bf_flow_comparison.png)

The [Lucas–Kanade method](https://publications.ri.cmu.edu/an-iterative-image-registration-technique-with-an-application-to-stereo-vision-ijcai) estimates motion using intensity gradients. [Work on 4D-STEM denoising](https://academic.oup.com/mam/article/30/Supplement_1/ozae044.950/7719892) observes feature flow between diffraction patterns. The position tests here use the local EuAl₄ dataset.

For **global Lucas–Kanade (LK)**, the unknown is one two-dimensional translation per neighboring pair, estimated across the disc interior. At each iteration the two frames are warped halfway toward alignment. If the residual at detector pixel p is the first warped intensity minus the second and g is their mean spatial gradient, solve a damped least-squares fit of g · δv to the residual. This pools directional information across the disc. Six iterations start from zero. **Dense LK** uses one incremental fit per pixel over 13 × 13 windows and averages the resulting flow with the template taper. **Robust LK** starts from the correlation peak and takes three residual-weighted updates. All three use the same step calibration and position fit as the correlation baseline.

The dense implementation recovers known translations of smooth random test images to within 0.021 detector pixel per component over four trial pairs. Its poorer performance here is consistent with spatially varying contrast or poorly constrained local flow. Averaging such vectors gives an unreliable common translation. This comparison only covers this window size and aggregation rule.

**Multi-channel refinement** instead operates on the scan coordinates. Sample 124 channels of the normalized, smoothed diffraction frames on a four-pixel detector grid. For each probe position, use its 24 nearest nominal scan neighbors to predict the channel intensities and their two scan-space derivatives with a Gaussian kernel (width 1.5 scan steps, ridge 0.03). The point itself is excluded from the local predictor. Fit a single position update across channels using the same damped gradient equations. Use two iterations anchored to the correlation estimate, or eight more weakly anchored iterations starting at the nominal grid for the standalone comparison. No crystal model or saved fit enters these updates.

| Method | Central BF R², center excluded | Full data, RMS vs 70-slice fit (pm) | Full data, streak / peak |
|---|---:|---:|---:|
| Nominal grid | 0.8440 | 13.64 | 5.01% |
| Correlation | 0.9268 | 6.43 | 0.584% |
| Global LK | 0.9256 | 6.56 | 0.571% |
| Dense LK | 0.8973 | 9.84 | 0.916% |
| Correlation + robust LK | 0.9262 | 6.23 | 0.600% |
| Multi-channel alone | 0.9145 | 7.25 | 0.625% |
| Correlation + multi-channel | 0.9276 | 6.13 | 0.528% |

The first numeric column uses the detector exclusion and row prediction protocol above. Other columns use all available BF pixels for motion. With center exclusion, multi-channel refinement reduced central prediction error in 15 of 25 nonoverlapping 20 × 20 tiles. On full data, the fitted fast/slow step disagreements against the 70-slice positions fell from 5.16/5.93 to 4.70/5.39 pm. These steps are differences of final fitted positions, distinct from the raw pair estimates reported earlier. The refinement improved agreement with each saved fit by 0.26–0.30 pm per component. Settings were explored on this scan, including the excluded-center scores. The small gain needs independent confirmation. Keep correlation as the baseline.

## Use the estimated coordinates in PtyRAD

Run [notebook 06](../notebooks/06_probe_positions.ipynb) and set `rotation_deg` after estimation. The default +34° matches the dataset 12 recipe. The plot rotates around the scan centroid, with positive x turning toward negative y. The CSV remains in original scan axes.

The [export helper](../tools/bf_ptyrad.py) writes a position-only HDF5 file for native PtyRAD 1.0.0. Its `Initializer._load_pos_from_foldslice` negates and reverses the `ppX` and `ppY` vectors, converts Å to pixels with the current reconstruction's `dx`, and shifts the scan onto the object canvas. The exporter compensates for these transformations so the loaded positions match diffraction frame order. Use the exported file only as a position source.

When the local dataset 12 pixel recipe and measurement cache are available, the notebook also writes a separate YAML with absolute local paths and its own output directory. To use another native PtyRAD recipe, replace these entries under `init_params` and retain the dataset's measurement orientation.

```yaml
init_params:
  pos_source: foldslice_hdf5
  pos_params: data/bf_test/positions_cross_correlation_34deg.h5
  pos_scan_affine: null
  pos_scan_flipT: null
  pos_scan_rand_std: null
```

The example path assumes the project root as the working directory. The angle is already applied. The recipe still allows PtyRAD to refine the positions during reconstruction.

## Reproduce

Run from the project root with NumPy, SciPy, Matplotlib and h5py available.

```powershell
.venv\Scripts\python.exe tools/bf_motion.py
.venv\Scripts\python.exe tools/bf_check.py
.venv\Scripts\python.exe tools/bf_validation.py
.venv\Scripts\python.exe tools/bf_flow.py
```

The optical-flow script requires PyTorch and uses CUDA when available. It saves [method metrics](../data/bf_test/flow_summary.csv) and [the refined positions](../data/bf_test/positions_multichannel.csv) separately. The two `flow_corrections_*.npz` files contain corrections for each method in Å ordered by the included names.

The validation script also uses tifffile. It writes [the full metrics](../data/bf_test/bf_validation.csv) and six float32 TIFFs for the central, tapered and wide apertures to the same local output directory.

The first script uses a checked, dataset-specific DM4 offset for `../Neural STEM Simulation/data/12/STEM SI.dm4`. It writes [positions.csv](../data/bf_test/positions.csv) plus diagnostics under the ignored `data/bf_test/` directory. Rows and columns are zero based. Positions are in Å in the original scan axes, x fast and y slow. The origin is the first nominal point. Apply the recipe's scan transform once when importing, and omit random position jitter. The second script reads the existing HDF5 fits for comparison and draws both figures.
