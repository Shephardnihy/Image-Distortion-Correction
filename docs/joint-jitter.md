# Joint specimen registration with optional wavelet jitter

The [original study scripts](https://github.com/Shephardnihy/Image-Distortion-Correction/tree/a74967f7782600d307c6084a9b75e2559751132a/tools) are archived at commit `a74967f`. Run the commands below from that revision on a CUDA machine with the two experimental TIFFs. Generate missing basis_more checkpoints with tools/run_capacity.py first. For current full-stack fits, use [notebook 07](../notebooks/07_model_comparison.ipynb).

~~~powershell
python tools/train_jitter_base.py
python tools/joint_jitter.py
python tools/joint_jitter.py --sparse
python tools/joint_jitter.py --full
python tools/joint_jitter.py --full --sparse
python tools/score_joint_jitter.py
python tools/plot_joint_jitter.py
~~~

The validation baseline excludes three 40-column strips plus 14 columns on either side from specimen initialization and every training stage. Scoring uses the inner 24 columns per strip, with a checked margin for inverse interpolation. The full-data experiment starts from the previously saved basis_more models. Both use a 3 × 128 sine specimen, 15 slow and 32 fast motion bases up to 80 cycles/frame, and the 18-mode column profile.

The displacement maps observed coordinates to the specimen. Four db4 detail levels add centered XY motion per row before specimen evaluation. Atoms crossing boundaries and approximation coefficients are omitted. This limits sensitivity near frame ends. Each frame and atom has its own XY pair. Regularized dual averaging shrinks the pair norm after accumulating gradients scaled by frame count times height. Noise in individual minibatches left nearly every group active with simple per-step shrinkage. The threshold accumulates step size times penalty. We reset the accumulator between stages.

Frozen refinement trains only wavelets for 180 updates. Joint refinement continues for 180 updates with Adam on all neural parameters and the shared profile, plus wavelet updates. The independent control starts from the same baseline with 180 neural updates using identical joint-stage pixel samples and no jitter. It matches extra neural updates, not total compute. Penalties were chosen empirically for the normalized intensities (EuAl4 0.06 and 0.18, CsV3Sb5 0.001 and 0.003). These are exploratory single fits.

[Scores](../data/joint_jitter/scores.csv) · [Figure](../data/joint_jitter/comparison.png)

| Full-stack fit | EuAl4 correlation | CsV3Sb5 interior correlation | CsV3Sb5 boundary fluctuation |
|---|---:|---:|---:|
| Expanded baseline | .87164 | .73336 | 566.7 |
| Extra neural updates | .87187 | .73386 | 565.8 |
| Frozen + wavelets | .87448 | .73340 | 566.6 |
| Joint + wavelets | .87481 | .73401 | 564.2 |
| Joint + stronger penalty | .87307 | .73389 | 564.9 |
| Previous local refinement | .87590 | .7553 | 502 |

The joint fit reduced held-out fluctuation relative to extra neural updates by 0.28–0.47% on EuAl4. On CsV3Sb5 the boundary strip improved by 0.11% while both interior strips worsened by less than 0.02%. These are temporal intensity RMS scores after 1.5 px smoothing. Full-stack metrics match the [earlier study](morning-2026-12-17.md). All exported row and column maps were monotonic. The weaker penalty retained about 79% of EuAl4 and 45% of CsV3Sb5 groups. The stronger penalty retained 25% and 12%. Fitted coefficients alone do not establish physical vibration.

Each output directory has corrected measured frames, their mean, model weights and fields.npz containing total row field, horizontal profile, wavelet field, coefficients, detail counts, stage loss and penalty. Reload weights into JitterSpecimen(frames, rows, width). Call jitter.restart() before a new training stage. The weights omit optimizer state.

The synthetic test in tests/test_jitter.py fits a damped burst using a known frozen neural specimen, additive noise and a separate zero-motion control. It isolates wavelet recovery with a synthetic-specific step size and penalty. It does not test simultaneous recovery of an unknown specimen.
