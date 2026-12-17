"""EuAl4 shared temporal INR. Fit left columns, evaluate right columns."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

from image_distortion_correction.shared_row import SharedRowINR

folder = Path('data/EuAl4_example_1')
out = folder / 'shared_inr_xy'
out.mkdir(exist_ok=True)
a = tif.imread(folder / 'PyImage_aligned.tif').astype('f')
torch.manual_seed(42)
model = SharedRowINR(2*a.shape[0], a.shape[1]).cuda()
def xy(v):
    pair = v.reshape(2,len(a),-1)
    return pair - pair.mean(1,keepdim=True)
rows = torch.arange(a.shape[1],device='cuda')[None,:]
batch = torch.arange(len(a),device='cuda')[:,None]
# Fourier shift theorem avoids an interpolation-dependent variance penalty.
train = torch.tensor(a[:, :, 20:660], device='cuda')
train = (train - train.mean((1,2), keepdim=True)) / train.std((1,2), keepdim=True)
freq = torch.fft.rfftfreq(640, device='cuda')[1:81]
spec = torch.fft.rfft(train * torch.hann_window(640, device='cuda'))[:, :, 1:81] / 640
optimizer = torch.optim.Adam([
    dict(params=list(model.slow.parameters()) + list(model.fast.parameters()), lr=.0005),
    dict(params=[model.rigid, *model.weights], lr=.025)])
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 600)
history = []
for step in range(601):
    dx, dy = xy(sum(model()))
    idx = (rows + dy).clamp(0,a.shape[1]-2)
    j = idx.long()
    base = spec[batch,j]
    shifted = base + (spec[batch,j+1]-base)*(idx-j)[...,None]
    aligned = shifted * torch.exp(2j * torch.pi * dx[..., None] * freq)
    # Maximize power in the updated stack mean. Penalize rapid row changes.
    power = aligned.mean(0).abs().square().sum(-1).mean()
    energy = aligned.abs().square().sum(-1).mean()
    loss = -.1 * power / energy + .001 * (dx.diff(dim=1).square().mean() + dy.diff(dim=1).square().mean())
    history.append(loss.item())
    if step % 100 == 0:
        print(step, loss.item(), dx.std().item(), flush=True)
    if step == 600:
        break
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()

rigid, slow, fast = [xy(v).detach().cpu().numpy() for v in model()]
dx = rigid + slow + fast
np.savez(out/'fields.npz', rigid=rigid, slow=slow, fast=fast, dx=dx[0], dy=dx[1], loss=history)
y,x = np.indices(a.shape[1:])


def warp(shifts):
    return np.stack([map_coordinates(f, [y+v[:,None], x+d[:, None]], order=1)
                     for f,d,v in zip(a, *shifts)])


def score(b):
    # Correlation with leave-one-out mean and odd/even mean correlation.
    roi = b[:, 20:-20, 700:950]
    r = gaussian_filter(roi,(0,1,1)) - gaussian_filter(roi,(0,10,10))
    r = r.reshape(len(r),-1).astype(float)
    r -= r.mean(1,keepdims=True)
    other = r.sum(0)-r
    ncc = (r*other).sum(1)/(np.linalg.norm(r,axis=1)*np.linalg.norm(other,axis=1))
    return ncc.mean(), np.corrcoef(r[::2].mean(0),r[1::2].mean(0))[0,1], r.mean(0).std()


print('RMS', np.sqrt((dx**2).mean((1,2))), 'min y step', (1+np.diff(dx[1])).min())
b = warp(dx)
tif.imwrite(out/'shared_inr.tif', b, photometric='minisblack')
mean = b.sum(0)/np.maximum((b>0).sum(0),1)
tif.imwrite(out/'shared_inr_mean.tif',mean.astype('f'))
fig, axes = plt.subplots(1,4,figsize=(13,3.6),layout='constrained')
print('rigid only', score(warp(rigid)))
print('rigid + slow', score(warp(rigid+slow)))
for ax, label, stack in zip(axes, ['Input','INR horizontal','INR horizontal + vertical','Existing corrected stack'],
                            [a,tif.imread(folder/'shared_inr/shared_inr.tif'),b,tif.imread(folder/'corrected_stack.tif').astype('f')]):
    print(label, score(stack))
    m = stack.mean(0)[350:580,710:940]
    ax.imshow(m, cmap='gray', vmin=27500, vmax=40000)
    ax.set_title(label)
    ax.axis('off')
fig.savefig(out/'comparison.png',dpi=100)

