"""Training routines shared by study scripts and notebook comparisons."""
import math

import numpy as np
import torch
from scipy.ndimage import maximum_filter

from .joint_specimen import JointSpecimen
from .patch_loss import patch_loss
from .shared_row import SharedRowINR


def seed_specimen(model, a, cols, center, morphology):
    h, w = a.shape[1:]
    # Seed some first-layer sine frequencies from training pixels alone.
    seed = np.zeros((h,w))
    seed[:,cols] = a.mean(0)[:,cols]-center
    power = abs(np.fft.rfft2(seed*np.outer(np.hanning(h),np.hanning(w))))
    fy,fx = np.where(power==maximum_filter(power,5))
    freqs = np.stack([fx/w,np.fft.fftfreq(h)[fy]],1)
    good = np.flatnonzero((np.linalg.norm(freqs,axis=1)<.16)&(np.linalg.norm(freqs,axis=1)>.02))
    if morphology:
        good = np.flatnonzero((fx+abs(np.fft.fftfreq(h)[fy])>0) & (np.linalg.norm(freqs,axis=1)<.05))
    top = good[np.argsort(power[fy,fx][good])[-24:]]
    with torch.no_grad():
        if morphology:
            model.first.weight.mul_(.15)
        model.first.weight[:2*len(top)].copy_(torch.tensor(np.repeat(freqs[top],2,0)*1000*np.pi))


def train_base(a, cols, center, scale, *, device, steps, edge, morphology,
               motion_options=None, study=None, verbose=False):
    n, h, w = a.shape
    pyramid = study == "pyramid"
    torch.manual_seed(42)
    model = JointSpecimen(n,h).to(device)
    if motion_options:
        # Preserve the specimen initialization and the pixel sampling stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model.motion = SharedRowINR(2*n,h,**motion_options).to(device)
    data = torch.tensor((a-center)/scale,device=device)
    seed_specimen(model, a, cols, center, morphology)
    m = model.motion
    opt = torch.optim.Adam([
        dict(params=model.first.parameters(),lr=.025),
        dict(params=[*model.hidden.parameters(),*model.output.parameters()],lr=.001),
        dict(params=[*m.slow.parameters(),*m.fast.parameters()],lr=.00035),
        dict(params=[m.rigid,*m.weights],lr=.04 if morphology else .012)])
    if edge:
        # Shared smooth profile, zero mean across columns and frames.
        axis = (torch.arange(w,device=device)+.5)/w
        modes = torch.cos(torch.pi*axis[:,None]*torch.arange(1,19,device=device))
        shape = torch.nn.Parameter(torch.randn(18,device=device)*.03)
        amplitude = torch.nn.Parameter(torch.zeros(n,device=device))
        opt.add_param_group(dict(params=[shape,amplitude],lr=.025))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    columns = torch.tensor(cols,device=device)
    if morphology:
        torch.manual_seed(43)
    use_patch = study in ("patch_validation","patch_full")
    rng = torch.Generator(device=device).manual_seed(77)
    allowed = torch.zeros(w,device=device,dtype=torch.bool)
    allowed[columns] = True
    history = []
    if pyramid:
        # Keep displacement and specimen coordinates in full-resolution pixels.
        if not edge:
            raise ValueError("Pyramid study requires full-stack profile fit")
        levels = {1:data}
        for factor in (2,4,8):
            levels[factor] = torch.nn.functional.interpolate(
                data[:,None], size=(h//factor,w//factor), mode="bilinear",
                align_corners=False,antialias=True)[:,0]
    for i in range(steps):
        if pyramid:
            stage = min(3, i*5//steps)
            factor = (8,4,2,1)[stage]
            level = levels[factor]
            hh,ww = level.shape[-2:]
            f,r,c = [torch.randint(k,(32768,),device=device) for k in (n,hh,ww)]
            yy,xx = (r+.5)*(h/hh)-.5,(c+.5)*(w/ww)-.5
            rigid,slow,fast = model.components()
            field = rigid + slow*(stage>=1) + fast*(stage>=3)
            profile = (amplitude-amplitude.mean())[:,None]*(modes@shape)*(stage>=2)
            ry,cx = yy.long().clamp(0,h-2),xx.long().clamp(0,w-2)
            shift = torch.lerp(field[:,f,ry],field[:,f,ry+1],yy-ry)
            scan = torch.lerp(profile[f,cx],profile[f,cx+1],xx-cx)
            pred = model.specimen(torch.stack((xx+shift[0]+scan, yy+shift[1]),1))
        else:
            f,r,j = [torch.randint(k,(32768,),device=device) for k in (n,h,len(cols))]
            c = columns[j]
        if edge and not pyramid:
            field = sum(model.components())
            profile = (amplitude-amplitude.mean())[:,None]*(modes@shape)
            xy = torch.stack((c+field[0,f,r]+profile[f,c],r+field[1,f,r]),1)
            pred = model.specimen(xy)
        elif not pyramid:
            pred,field = model(f,r,c)
        slope = field.diff(dim=2)
        target = level if pyramid else data
        loss = (pred-target[f,r,c]).square().mean() + .01*slope.square().mean()
        loss = loss + 3*torch.relu(slope.abs()-.22).square().mean()+(.000003 if morphology else .0005)*field.square().mean()
        if edge:
            loss = loss + .3*profile.diff(dim=1).square().mean()
        if use_patch and i>=200:
            local = patch_loss(data,field,profile,allowed,rng,size=24 if i%2 else 40)
            loss = loss + (.12 if morphology else .5)*local
        opt.zero_grad()
        loss.backward()
        if i<min(100, steps//4):
            m.zero_grad(set_to_none=True)
            if edge:
                amplitude.grad = shape.grad = None
        opt.step()
        scheduler.step()
        history.append(loss.detach())
        if verbose and (i+1)%300==0:
            print(i+1,torch.stack(history[-100:]).mean().item(),field.std().item(),flush=True)
    return model, (shape, amplitude, modes) if edge else None, torch.stack(history).cpu().numpy()


def refine(model, data, cols, morph, stage, penalty, steps=180):
    joint = stage != "frozen"
    jitter = stage != "control"
    model.requires_grad_(joint)
    model.jitter.requires_grad_(jitter)
    model.zero_grad(set_to_none=True)
    model.jitter.restart()
    net = model.net
    if joint:
        opt = torch.optim.Adam([
            dict(params=net.first.parameters(), lr=.001),
            dict(params=[*net.hidden.parameters(), *net.output.parameters()], lr=.00004),
            dict(params=[*net.motion.slow.parameters(), *net.motion.fast.parameters()], lr=.000015),
            dict(params=[net.motion.rigid, *net.motion.weights], lr=.0016 if morph else .00048),
            dict(params=[model.shape, model.amplitude], lr=.001)])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n, h, _ = data.shape
    device = data.device
    rng = torch.Generator(device=device).manual_seed(81 if joint else 80)
    f = torch.arange(n, device=device).repeat_interleave(h).repeat(3)
    r = torch.arange(h, device=device).repeat(3*n)
    history = []
    for i in range(steps):
        if joint:
            opt.zero_grad(set_to_none=True)
        c = cols[torch.randint(len(cols), f.shape, generator=rng, device=device)]
        pred, field, profile = model(f, r, c)
        slope = field.diff(dim=2)
        mse = (pred-data[f,r,c]).square().mean()
        loss = mse + .01*slope.square().mean() + 3*torch.relu(slope.abs()-.22).square().mean()
        loss = loss + (.000003 if morph else .0005)*field.square().mean() + .3*profile.diff(dim=1).square().mean()
        loss.backward()
        if jitter:
            rate = (.16 if morph else .08) * (.51 + .49*math.cos(math.pi*i/steps))
            model.jitter.step(rate, penalty)
        if joint:
            opt.step()
            scheduler.step()
        history.append(mse.detach())
    return torch.stack(history).cpu().numpy()
