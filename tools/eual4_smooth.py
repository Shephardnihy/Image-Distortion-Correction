"""Controlled comparison of smooth within-line XY motion on EuAl4."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from torch.nn.functional import grid_sample

from image_distortion_correction.shared_row import SharedRowINR

folder = Path('data/EuAl4_example_1')
out = folder / 'smooth_xy'
out.mkdir(exist_ok=True)
a = tif.imread(folder / 'PyImage_aligned.tif').astype('f')
n,h,w = a.shape
# Reserve two strips including guard bands, so evaluation tests interpolation.
cols = np.r_[20:240:4, 400:620:4, 780:960:4]
train = torch.tensor(gaussian_filter(a,(0,1.4,1.4)),device='cuda')
train = (train-31000)/2500
x = torch.tensor(cols,device='cuda',dtype=torch.float32)
y = torch.arange(h,device='cuda',dtype=torch.float32)
base = torch.stack(torch.broadcast_tensors(x,y[:,None]),-1)
scale = train.new_tensor([2/(w-1),2/(h-1)])
modes = np.polynomial.legendre.legvander(np.linspace(-1,1,w),3).astype('f').T.copy()


def fit(k):
    torch.manual_seed(42)
    model = SharedRowINR(2*n*k,h).cuda()
    opt = torch.optim.Adam([
        dict(params=list(model.slow.parameters())+list(model.fast.parameters()),lr=.0005),
        dict(params=[model.rigid,*model.weights],lr=.025)])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,400)
    basis = train.new_tensor(modes[:k,cols])
    deriv = train.new_tensor(np.gradient(modes[:k],axis=1)[:,::20]*100)
    check_basis = train.new_tensor(modes[:k,::49])
    history = []
    for step in range(401):
        pieces = []
        for v in model():
            p = v.view(2,k,n,-1)
            pieces.append(p-p.mean(2,keepdim=True))
        coeff = sum(pieces).permute(0,2,3,1).contiguous()
        delta = coeff @ basis
        grid = (base + delta.permute(1,2,3,0))*scale-1
        warped = grid_sample(train[:,None],grid,align_corners=True)[:,0,16:-16]
        warped = warped-warped.mean((1,2),keepdim=True)
        coherence = warped.mean(0).square().mean()/warped.square().mean()
        loss = -coherence + .01*delta.diff(dim=2).square().mean() + .02*(coeff@deriv).square().mean()
        # Include unsampled borders in the strain penalty.
        slope = (coeff @ check_basis).diff(dim=2)
        loss = loss + 3*torch.relu(slope.abs()-.22).square().mean() + .0005*delta.square().mean()
        history.append(loss.item())
        if step%100==0:
            print(k,step,history[-1],flush=True)
        if step==400:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    np.savez(out/f'fields_{k}.npz',**dict(zip(['rigid','slow','fast'],[p.detach().cpu().numpy() for p in pieces])),
             modes=modes[:k],loss=history)
    return coeff.detach().cpu().numpy()


def warp(c):
    b = np.empty_like(a)
    y,x = np.indices((h,w),dtype='f')
    jac = []
    for i in range(n):
        u,v = np.einsum('ijk,kl->ijl',c[:,i],modes[:c.shape[-1]])
        uy,ux = np.gradient(u)
        vy,vx = np.gradient(v)
        jac.append(((1+ux)*(1+vy)-uy*vx).min())
        b[i] = map_coordinates(a[i],[y+v,x+u],order=1)
    print('min Jacobian',min(jac),flush=True)
    return b


def report(b):
    scores = []
    for left in [270,650]:
        roi = b[:,20:-20,left:left+100]
        r = gaussian_filter(roi,(0,1,1))-gaussian_filter(roi,(0,10,10))
        r = r.reshape(n,-1).astype(float)
        r -= r.mean(1,keepdims=True)
        other = r.sum(0)-r
        scores.append((r*other).sum(1)/(np.linalg.norm(r,axis=1)*np.linalg.norm(other,axis=1)))
    print('held out',np.mean(scores,axis=1),np.mean(scores),flush=True)
    return np.mean(scores,axis=0)


if __name__ == '__main__':
    fig, axes = plt.subplots(1,4,figsize=(12,3.5),layout='constrained')
    results = {}
    for ax,k,label in zip(axes,[0,1,2,4],['Input','Constant per row','Linear per row','Cubic per row']):
        b = a if not k else warp(fit(k))
        results[str(k)] = report(b)
        mean = (b.sum(0)/np.maximum((b>0).sum(0),1)).astype('f')
        if k:
            tif.imwrite(out/f'xy_{k}.tif',b,photometric='minisblack')
            tif.imwrite(out/f'mean_{k}.tif',mean)
        ax.imshow(mean[410:510,650:750],cmap='gray',vmin=27500,vmax=40000)
        ax.set_title(label)
        ax.axis('off')
    np.savez(out/'scores.npz',**results)
    fig.savefig(out/'comparison.png',dpi=100)

