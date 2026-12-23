"""Sparse Fourier row fits shared by the notebook and study scripts."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.nn.functional import grid_sample
from .shared_row import SharedRowINR
from .displacement_models import _spline_coordinates


def row_basis(a, bins):
    h = a.shape[1]
    y = torch.arange(h, device=a.device)
    idx, weights = _spline_coordinates(y / (h-1), 12)
    spline = torch.linalg.qr(a.new_zeros(h, 12).scatter_(1, idx, weights))[0]
    k = a.new_tensor(bins)
    phase = 2 * torch.pi * k[:, None] * y.double() / h
    waves = torch.stack((phase.cos(), phase.sin()), 1).float() * (2/h)**.5
    if h % 2 == 0 and bins[-1] == h//2:
        waves[-1, 0] /= 2**.5
        waves[-1, 1] = 0
    basis = torch.cat((spline.T, waves.flatten(0, 1)))
    return basis


def fit_x(a, bins, strength, steps=400):
    # Horizontal shifts preserve row power. Maximize coherent power across frames.
    n, h, w = a.shape
    a = a - a.mean((1, 2), keepdim=True)
    a = a / a.std((1, 2), keepdim=True)
    # Taper both ends, so the nonperiodic specimen edge has no wrap discontinuity.
    taper = a.new_ones(w)
    win = torch.hann_window(80, device=a.device)
    taper[:40], taper[-40:] = win[:40], win[40:]
    m = w // 8
    z = torch.fft.rfft(a * taper)[:, :, 1:m+1] / w
    omega = 2 * torch.pi * torch.arange(1, m+1, device=a.device) / w
    # Normalize by typical curvature so the shrinkage scale is comparable in pixels.
    curvature = (z.abs().square() * omega.square()).sum(-1).mean()
    basis = row_basis(a, bins)
    p = a.new_zeros(n, len(basis))
    q = p.clone()
    history = []
    # Accelerated proximal gradient with shared support across frames and phases.
    step = .12
    for i in range(steps):
        dx = q @ basis
        shifted = z * torch.exp(1j * dx[..., None] * omega)
        mean = shifted.mean(0)
        grad = ((shifted * mean.conj()).imag * omega).sum(-1) / curvature
        v = q - step * (grad @ basis.T)
        v -= v.mean(0)
        groups = v[:, 12:].reshape(n, -1, 2)
        norm = torch.linalg.vector_norm(groups, dim=(0, 2))
        groups.mul_((1 - step * strength * (n*h)**.5 / norm.clamp_min(1e-12)).relu()[None,:,None])
        q = v + (i / (i+3)) * (v-p)
        p = v
        history.append(mean.abs().square().sum(-1).mean())
    amp = p[:, 12:].reshape(n, -1, 2).square().sum(2).mean(0).sqrt() / h**.5
    return (p @ basis).cpu().numpy(), amp.cpu().numpy(), torch.stack(history).cpu().numpy()


def fit_xy(a, bins, strength, *, steps=450, drift=None, details=None, wave_strength=0.0):
    n,h,w = a.shape
    y = torch.arange(h,device=a.device)
    basis = row_basis(a, bins)
    if drift is not None:
        basis = torch.cat((drift, basis[12:]))
    start = len(basis) - 2*len(bins)
    end = len(basis)
    if details is not None:
        basis = torch.cat((basis, details))
    p = a.new_zeros(n,2,len(basis))
    q = p.clone()
    gy,gx = torch.gradient(a,dim=(1,2))
    images = torch.stack((a,gx,gy),1)
    curvature = (gx.square()+gy.square()).mean()
    x = torch.arange(20,w-20,2,device=a.device)
    grid = torch.stack(torch.meshgrid(y,x,indexing="ij")[::-1],-1).float()
    scale = a.new_tensor([2/(w-1),2/(h-1)])
    history = []
    step = .08
    for i in range(steps):
        d = q @ basis
        if details is not None:
            d -= d.mean(0)
        coords = (grid+d.transpose(1,2)[:,:,None])*scale-1
        warped = torch.nn.functional.grid_sample(images,coords,padding_mode="border",align_corners=True)
        error = warped[:,0] - warped[:,0].mean(0)
        grad = (error[:,None]*warped[:,1:]).mean(-1)/curvature
        # Penalize vertical strain to prevent scan-line crossings.
        strain = d[:,1].diff(dim=1)
        force = .3*strain + 2*(strain+.55).clamp_max(0)
        grad[:,1,1:] += force
        grad[:,1,:-1] -= force
        if details is not None:
            # Center the reconstructed field, allowing single-frame transients.
            grad -= grad.mean(0)
        v = q - step*(grad @ basis.T)
        if details is None:
            v -= v.mean(0)
        else:
            coeff = v[:,:,end:]
            norm = torch.linalg.vector_norm(coeff,dim=1,keepdim=True)
            coeff.mul_((1-step*wave_strength/norm.clamp_min(1e-12)).relu())
        groups = v[:,:,start:end].reshape(n,2,-1,2)
        norm = torch.linalg.vector_norm(groups,dim=(0,1,3))
        groups.mul_((1-step*strength*(n*h)**.5/norm.clamp_min(1e-12)).relu()[None,None,:,None])
        q = v + min(i/(i+3),.94)*(v-p)
        p = v
        history.append(error.square().mean())
    if drift is not None:
        return p, basis, torch.stack(history)
    amp = p[:,:,start:end].reshape(n,2,-1,2).square().sum((1,3)).mean(0).sqrt()/h**.5
    return (p@basis).cpu().numpy(),amp.cpu().numpy(),torch.stack(history).cpu().numpy()


def fit_smooth(a, k, device, steps=400):
    n,h,w = a.shape
    cols = np.arange(0, w, 4)
    train = torch.tensor(gaussian_filter(a,(0,1.4,1.4)),device=device)
    train = (train-train.mean())/train.std()
    x = torch.tensor(cols,device=device,dtype=torch.float32)
    y = torch.arange(h,device=device,dtype=torch.float32)
    base = torch.stack(torch.broadcast_tensors(x,y[:,None]),-1)
    scale = train.new_tensor([2/(w-1),2/(h-1)])
    modes = np.polynomial.legendre.legvander(np.linspace(-1,1,w),3).astype('f').T.copy()
    torch.manual_seed(42)
    model = SharedRowINR(2*n*k,h).to(device)
    opt = torch.optim.Adam([
        dict(params=list(model.slow.parameters())+list(model.fast.parameters()),lr=.0005),
        dict(params=[model.rigid,*model.weights],lr=.025)])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    basis = train.new_tensor(modes[:k,cols])
    deriv = train.new_tensor(np.gradient(modes[:k],axis=1)[:,::20]*100)
    check_basis = train.new_tensor(modes[:k,::49])
    history = []
    for step in range(steps+1):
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
        if step==steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    offsets = coeff.detach().cpu().numpy() @ modes[:k]
    return offsets.transpose(1, 0, 2, 3), np.asarray(history)


def fit_shared(train, xy, steps=600):
    n, h, w = train.shape
    device = train.device
    torch.manual_seed(42)
    model = SharedRowINR(2*n if xy else n, h).to(device)
    rows = torch.arange(h, device=device)[None, :]
    batch = torch.arange(n, device=device)[:, None]
    train = (train - train.mean((1,2), keepdim=True)) / train.std((1,2), keepdim=True)
    freq = torch.fft.rfftfreq(w, device=device)[1:w//8+1]
    spec = torch.fft.rfft(train * torch.hann_window(w, device=device))[:, :, 1:w//8+1] / w
    optimizer = torch.optim.Adam([
        dict(params=[*model.slow.parameters(), *model.fast.parameters()], lr=.0005),
        dict(params=[model.rigid, *model.weights], lr=.025)])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    history = []
    for step in range(steps+1):
        shifts = sum(model())
        shifted = spec
        if xy:
            pair = shifts.reshape(2, n, h)
            dx, dy = pair - pair.mean(1, keepdim=True)
            idx = (rows + dy).clamp(0, h-2)
            j = idx.long()
            shifted = torch.lerp(spec[batch,j], spec[batch,j+1], (idx-j)[...,None].to(spec.dtype))
        else:
            dx, dy = shifts, torch.zeros_like(shifts)
        aligned = shifted * torch.exp(2j * torch.pi * dx[..., None] * freq)
        power = aligned.mean(0).abs().square().sum(-1).mean()
        loss = -power + .0003 * dx.diff(dim=1).square().mean()
        if xy:
            energy = aligned.abs().square().sum(-1).mean()
            loss = -.1 * power / energy + .001 * (dx.diff(dim=1).square().mean() + dy.diff(dim=1).square().mean())
        history.append(loss.detach())
        if step == steps:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return torch.stack((dx, dy), 1).detach().cpu().numpy(), torch.stack(history).cpu().numpy()
