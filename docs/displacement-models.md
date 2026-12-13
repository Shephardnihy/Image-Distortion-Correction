# Displacement model comparison

The short CUDA runs used an NVIDIA GeForce RTX 4080 SUPER and PyTorch 2.8.0+cu128. Each fit used the first frame as the reference, a half-resolution and a full-resolution level, and regularization weight 20. The benchmark uses direct fits and disables shared bias reduction to measure the pairwise models.

The synthetic case contains two 64 × 80 frames with a known horizontal displacement that varies affinely along each scan line. Unregistered overlap NCC was 0.8664 and mean endpoint error was 1.202 px. The iteration cap was 40 per level.

| Model | Parameters per frame | NCC | Endpoint error (px) | Time (s) | Peak CUDA (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 10,240 | 0.9885 | 0.336 | 0.56 | 1.1 |
| Rigid line | 128 | 0.9800 | 0.410 | 0.64 | 0.9 |
| Affine line | 256 | 0.9875 | 0.340 | 0.70 | 0.9 |
| Temporal B-spline | 24 | 0.9802 | 0.404 | 0.58 | 1.4 |
| Temporal Fourier | 40 | 0.9801 | 0.409 | 0.86 | 17.8 |
| Temporal SIREN | 338 | 0.9803 | 0.404 | 0.88 | 18.5 |
| Spatial IDIR | 354 | 0.9878 | 0.333 | 0.55 | 18.5 |
| Temporal Gaussian | 48 | 0.9803 | 0.404 | 0.61 | 18.0 |
| Spatial Gaussian | 128 | 0.9869 | 0.346 | 0.56 | 17.1 |
| Hybrid with line residual | 168 | 0.9800 | 0.409 | 0.96 | 17.8 |

The pilot used three 512 × 512 HAADF scans from the local cache. The iteration cap was 12 per level. Initial overlap NCC was 0.5111. The fitted fields retained at least 99.2% overlap for every model. Real displacement ground truth is unavailable.

| Model | Parameters per frame | NCC | Time (s) | Peak CUDA (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Dense | 524,288 | 0.6820 | 0.37 | 100.5 |
| Rigid line | 1,024 | 0.5988 | 0.25 | 68.0 |
| Affine line | 2,048 | 0.5860 | 0.20 | 68.1 |
| Temporal B-spline | 24 | 0.6317 | 0.47 | 86.3 |
| Temporal Fourier | 40 | 0.6485 | 0.83 | 110.5 |
| Temporal SIREN | 338 | 0.6536 | 0.88 | 236.2 |
| Spatial IDIR | 354 | 0.6529 | 1.16 | 238.2 |
| Temporal Gaussian | 48 | 0.6328 | 1.90 | 86.1 |
| Spatial Gaussian | 128 | 0.6295 | 0.23 | 85.1 |
| Hybrid with line residual | 1,064 | 0.6148 | 0.84 | 112.5 |

These are single-run smoke measurements. Timings include preprocessing, fitting, and reconstruction. Peak allocation includes PyTorch workspaces and activation tensors. The short iteration limits and unmodified model defaults can affect the ordering. The spatial Gaussian model uses fixed Gaussian geometry. The raster-time models assume the same forward raster timing for all frames, and the benchmark uses normalized time.
