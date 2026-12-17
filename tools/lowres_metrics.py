from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

p = Path('data/CsV3Sb5 LowRes')
out = p / 'trial'


def edge(b, threshold=20000):
    profile = gaussian_filter(b[:, :, 500:1000], (0, 1, 6))
    return 500 + np.argmax(profile < threshold, axis=2)


# Fit relative horizontal shifts only, retaining the common contour.
raw = tif.imread(p / 'Stack.tif').astype('f')
e = edge(raw)
shift = gaussian_filter1d(e - e.mean(0), 2, axis=1)
y, x = np.indices(raw.shape[1:])
aligned = np.stack([map_coordinates(frame, [y, x + dx[:, None]], order=1)
                    for frame, dx in zip(raw, shift)])
tif.imwrite(out / 'line.tif', aligned, photometric='minisblack')
np.save(out / 'line_dx.npy', shift)
fig, axes = plt.subplots(3, 4, figsize=(13, 9), layout='constrained',
                         gridspec_kw={'height_ratios': [1, .8, .55]})
for col, (name, label) in enumerate(zip(['Stack', 'dense', 'temporal_siren', 'line'],
                                       ['Input', 'Dense', 'Temporal SIREN', 'Edge-guided rows'])):
    file = out / (name + '.tif')
    a = tif.imread(file) if col else raw
    # Zeros mark missing samples in this strictly positive acquisition.
    mean = a.sum(0) / np.maximum((a > 0).sum(0), 1)
    tif.imwrite(out / (name + '_mean.tif'), mean.astype('f'))
    region = a[:, 80:944, 100:480]
    halves = [region[k::2].mean(0) for k in range(2)]
    corr = np.corrcoef([(gaussian_filter(h, 3) - gaussian_filter(h, 20)).ravel()
                        for h in halves])[0, 1]
    for threshold in (20000, 26000):
        traces = edge(a[:, 20:-20], threshold)
        residual = traces - traces.mean(0)
        residual -= residual.mean(1, keepdims=True)
        print(name, threshold, 'row RMS, mean contour SD, interior correlation',
              residual.std(), traces.mean(0).std(), corr, flush=True)
    top, mid, bottom = axes[:, col]
    top.imshow(mean, cmap='gray', vmin=3500, vmax=44000)
    top.set_title(label)
    mid.imshow(gaussian_filter(mean, 2)[400:700, 100:480], cmap='gray',
               vmin=33000, vmax=40000)
    top.axis('off')
    mid.axis('off')
    bottom.plot(np.arange(20, 1004), residual.T, lw=.35, alpha=.55, color='#006882')
    bottom.set(ylim=(-40, 40), xlabel='Scan row')
    if not col:
        bottom.set_ylabel('Edge residual (px)')
fig.savefig(out / 'comparison.png', dpi=110)
