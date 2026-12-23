# Residual registration experiments · December 17, 2026

The best full-stack scores among the four follow-up methods came from local refinement. For EuAl₄ the spectral method transferred slightly better to three strips withheld from refinement. For CsV₃Sb₅ the gains were concentrated at the specimen boundary.

## Design

All tests start with the existing single-scale joint specimen and motion model using 15 slow and 32 fast bases, capped at 80 cycles per frame. We froze those networks. These experiments test residual corrections on top of the fitted model. None requires pixel dwell time or boundary detection. The original measured pixels are resampled once through the composed inverse mapping.

- **Targeted band** uses a Gaussian window centered at 145 cycles per frame with a width of 6 cycles (one standard deviation). This was a candidate EuAl₄ spectral feature. Applying it to morphology serves as a comparison.
- **Spectral** estimates horizontal and vertical motion from linearized image gradients. It splits columns into alternating 32-pixel groups and retains frequencies in proportion to the agreement between their estimated shifts. The frequency axis follows scan rows.
- **Temporal** smooths the spectral correction across consecutive frames with a Gaussian of standard deviation 0.85 frame. It tests persistence across scans.
- **Local** estimates motion independently within nine overlapping horizontal windows and blends the results. The row smoothing standard deviation is 3 pixels. Window width is one tenth of the frame width (one standard deviation).

## Results

| EuAl₄ | Correlation ↑ | Horizontal RMS (px) ↓ | Vertical RMS (px) ↓ |
|---|---:|---:|---:|
| Starting model | .8716 | .271 | .235 |
| Targeted band | .8722 | .271 | .235 |
| Spectral | .8757 | .261 | .225 |
| Temporal | .8738 | .265 | .230 |
| Local | .8759 | .250 | .215 |
| Dense Berkels | .9686 | .107 | .088 |

| CsV₃Sb₅ | Interior correlation ↑ | Boundary-region fluctuation (counts) ↓ |
|---|---:|---:|
| Starting model | .7334 | 567 |
| Targeted band | .7334 | 567 |
| Spectral | .7421 | 513 |
| Temporal | .7382 | 538 |
| Local | .7553 | 502 |
| Dense Berkels | .7788 | 817 |

EuAl₄ correlation compares each bandpass-filtered frame to the average of the remaining frames. Lattice motion uses local phase from two Bragg reflections. CsV₃Sb₅ correlation compares filtered odd and even averages in the specimen interior. The boundary metric is RMS temporal fluctuation after spatial smoothing in columns 540–939, excluding 50 rows at either end. It is sensitive to blur and intensity changes.

## Transfer and limitations

We withheld columns 110–149, 320–359 and 690–729 with 14-column guards from the residual solve only. The starting model saw all pixels. EuAl₄ spectral refinement reduced smoothed temporal RMS by 0.76%, 0.75% and 1.08% respectively. Local refinement reduced it by 0.70%, 0.57% and 0.65%. For CsV₃Sb₅ local refinement increased fluctuation by 0.47% and 0.32% in the first two strips and reduced it by 4.32% in the boundary strip. Small differences may include interpolation effects. These tests measure consistency and cannot establish absolute scanner calibration or ground-truth strain.

The minimum Jacobian of the additional local map was 0.87 on EuAl₄ and 0.42 on CsV₃Sb₅. Inspect compression near the boundary before measuring shape. No result demonstrates the physical origin of the 145-cycle feature.

[Experiment code](https://github.com/Shephardnihy/Image-Distortion-Correction/blob/a74967f7782600d307c6084a9b75e2559751132a/tools/residual_study.py) · [Complete metrics](../data/residual_study.csv) · [EuAl₄ local stack](../data/EuAl4_example_1/residual_local/corrected.tif) · [CsV₃Sb₅ local stack](../data/CsV3Sb5%20LowRes/residual_local/corrected.tif)
