from argparse import Namespace
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import tifffile as tif
from lowres_inr import fit, scores
from scipy.ndimage import map_coordinates

p = Path('data/CsV3Sb5 LowRes')
out = p / 'trial'
a = tif.imread(p/'Stack.tif').astype('f')
saved = np.load(out/'shared_inr_dx.npz')['dx']
losses, fields = [], []


def monitor(step, loss, dx):
    losses.append(loss)
    if step % 10 == 0:
        fields.append(dx)


fit(a, Namespace(steps=600, depths=[2, 4]), monitor, extra=600)
losses = torch.stack(losses).cpu().numpy()
fields = torch.stack(fields).cpu().numpy()
rms = lambda x: np.sqrt(np.mean(x**2, axis=(-2,-1)))
print('reproduction RMS', rms(fields[60]-saved))
for i in [0,100,300,500,550,590,600,700,900,1100,1200]:
    print(i, losses[i], rms(fields[i//10]-fields[60]))
print('last 100',rms(fields[-1]-fields[-11]))
y,x = np.indices(a.shape[1:])
b = np.stack([map_coordinates(f,[y,x+d[:,None]],order=1) for f,d in zip(a,fields[-1])])
print(scores(b))
np.savez(out/'convergence.npz', loss=losses, dx_every_10=fields)
fig, ax = plt.subplots(2,1,figsize=(9,5),layout='constrained',sharex=True)
ax[0].plot(losses,color='#00777a')
ax[0].set(ylabel='Joint loss',ylim=(34,45))
ax[0].set_title('Late training detail   ·   initial loss %.2f' % losses[0],loc='left')
ax[1].plot(np.arange(10,1201,10),rms(np.diff(fields,axis=0)),color='#00777a')
ax[1].set(yscale='log',ylabel='10-step RMS change (px)',xlabel='Optimization step')
for t in ax:
    t.axvline(600,color='#bd5624',ls='--')
    t.grid(alpha=.2)
    t.set_xlim(0,1200)
fig.savefig(out/'convergence.png',dpi=140)
