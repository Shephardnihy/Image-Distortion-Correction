"""EuAl4 joint specimen and motion fit. Default uses same held-out strips as smooth_xy."""
import argparse
from time import perf_counter
from image_distortion_correction.patch_loss import patch_loss
from pathlib import Path
import numpy as np
import torch
import tifffile as tif
from scipy.ndimage import map_coordinates, maximum_filter
from image_distortion_correction.joint_specimen import JointSpecimen
from image_distortion_correction.shared_row import SharedRowINR




def correct(a, field, profile=None):
    _,h,w = a.shape
    # Invert observed -> specimen map by monotonic interpolation per frame.
    y,x = np.indices((h,w),dtype='f')
    b = np.empty_like(a)
    rows = np.arange(h)
    for i,(u,v) in enumerate(zip(*field)):
        mapped = rows+v
        if np.min(np.diff(mapped)) <= 0:
            raise ValueError('Row order reversed')
        src = np.interp(rows,mapped,rows,left=-1,right=h)
        src_x = x-np.interp(src,rows,u)[:,None]
        if profile is not None:
            axis = np.arange(w)
            projected = axis + profile[i]
            if np.min(np.diff(projected)) <= 0:
                raise ValueError("Column order reversed")
            src_x = np.interp(src_x, projected, axis, left=-1, right=w)
        b[i] = map_coordinates(a[i],[np.broadcast_to(src[:,None],y.shape),src_x],order=1)
    return b


def run(full, edge=False, paired=False, morphology=False, study=None, motion_options=None, train_columns=None):
    folder = Path("data/CsV3Sb5 LowRes" if morphology else "data/EuAl4_example_1")
    a = tif.imread(folder/("Stack.tif" if morphology else "PyImage_aligned.tif")).astype("f")
    n,h,w = a.shape
    out = folder/('joint_full' if full else 'joint_validation')
    if paired:
        out = folder / ("edge_full" if full else ("edge_test" if edge else "edge_control"))
    if morphology:
        out = folder / ("joint_profile" if edge else "joint_control")
    if study:
        out = folder / study
    out.mkdir(exist_ok=True)
    timed = study in ("pyramid", "timed_single")
    pyramid = study == "pyramid"
    if timed:
        torch.cuda.synchronize()
        start = perf_counter()
    torch.manual_seed(42)
    model = JointSpecimen(n,h).cuda()
    if motion_options:
        # Preserve the specimen initialization and the pixel sampling stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model.motion = SharedRowINR(2*n,h,**motion_options).cuda()
    cols = np.arange(w) if full else np.r_[20:240:4,400:620:4,780:960:4]
    if paired and not full:
        cols = np.r_[0:60,110:185,235:320,370:660,730:w]
    if morphology and not full:
        cols = np.r_[0:155,245:365,455:680,770:w]
    if train_columns is not None:
        cols = np.asarray(train_columns)
    center, scale = (24000, 8000) if morphology else (31000,2500)
    data = torch.tensor((a-center)/scale,device='cuda')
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
        model.first.weight[:48].copy_(torch.tensor(np.repeat(freqs[top],2,0)*1000*np.pi))
    m = model.motion
    opt = torch.optim.Adam([
        dict(params=model.first.parameters(),lr=.025),
        dict(params=[*model.hidden.parameters(),*model.output.parameters()],lr=.001),
        dict(params=[*m.slow.parameters(),*m.fast.parameters()],lr=.00035),
        dict(params=[m.rigid,*m.weights],lr=.04 if morphology else .012)])
    if edge:
        # Shared smooth profile, zero mean across columns and frames.
        axis = (torch.arange(w,device="cuda")+.5)/w
        modes = torch.cos(torch.pi*axis[:,None]*torch.arange(1,19,device="cuda"))
        shape = torch.nn.Parameter(torch.randn(18,device="cuda")*.03)
        amplitude = torch.nn.Parameter(torch.zeros(n,device="cuda"))
        opt.add_param_group(dict(params=[shape,amplitude],lr=.025))
    steps = 1200 if paired else 1800
    if morphology:
        steps = 1800
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    columns = torch.tensor(cols,device='cuda')
    if morphology:
        torch.manual_seed(43)
    use_patch = study in ("patch_validation","patch_full")
    rng = torch.Generator(device="cuda").manual_seed(77)
    allowed = torch.zeros(w,device="cuda",dtype=torch.bool)
    allowed[columns] = True
    history = []
    if pyramid:
        # Keep displacement and specimen coordinates in full-resolution pixels.
        if not (full and paired and edge):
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
            f,r,c = [torch.randint(k,(32768,),device='cuda') for k in (n,hh,ww)]
            yy,xx = (r+.5)*(h/hh)-.5,(c+.5)*(w/ww)-.5
            rigid,slow,fast = model.components()
            field = rigid + slow*(stage>=1) + fast*(stage>=3)
            profile = (amplitude-amplitude.mean())[:,None]*(modes@shape)*(stage>=2)
            ry,cx = yy.long().clamp(0,h-2),xx.long().clamp(0,w-2)
            shift = torch.lerp(field[:,f,ry],field[:,f,ry+1],yy-ry)
            scan = torch.lerp(profile[f,cx],profile[f,cx+1],xx-cx)
            pred = model.specimen(torch.stack((xx+shift[0]+scan, yy+shift[1]),1))
        else:
            f,r,j = [torch.randint(k,(32768,),device="cuda") for k in (n,h,len(cols))]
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
        if i<100:
            m.zero_grad(set_to_none=True)
            if edge:
                amplitude.grad = shape.grad = None
        opt.step()
        scheduler.step()
        history.append(loss.detach())
        if (i+1)%300==0:
            print(i+1,torch.stack(history[-100:]).mean().item(),field.std().item(),flush=True)
    with torch.no_grad():
        parts = [p.cpu().numpy() for p in model.components()]
        xy = torch.cartesian_prod(torch.arange(h),torch.arange(w)).flip(1).float().cuda()
        specimen = torch.cat([model.specimen(q) for q in xy.split(32768)]).view(h,w)
        specimen_image = specimen.cpu().numpy()*scale+center
    if timed:
        offset = ((amplitude-amplitude.mean())[:,None]*(modes@shape)).detach().cpu().numpy()
        b = correct(a,sum(parts),offset)
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        print(folder,study,elapsed,flush=True)
        (out/'seconds.txt').write_text(str(elapsed))
        tif.imwrite(out/'corrected.tif',b,photometric='minisblack')
        tif.imwrite(out/'mean.tif',(b.sum(0)/np.maximum((b>0).sum(0),1)).astype('f'))
        np.save(out/'profile.npy',offset)
    tif.imwrite(out/'specimen.tif',specimen_image)
    torch.save(model.state_dict(),out/'model.pt')
    np.savez(out/'fields.npz',rigid=parts[0],slow=parts[1],fast=parts[2],loss=torch.stack(history).cpu().numpy())
    if timed:
        return
    if paired:
        offset = None
        if edge:
            offset = ((amplitude-amplitude.mean())[:,None]*(modes@shape)).detach().cpu().numpy()
            np.savez(out/"edge.npz", profile=offset, shape=shape.detach().cpu().numpy(), amplitude=amplitude.detach().cpu().numpy())
            print("min x spacing",np.min(1+np.diff(offset)),flush=True)
        export(a, parts,out,True,offset)
    else:
        export(a, parts, out, full)


def export(a, parts, out, full, offset=None):
    b = correct(a, sum(parts),offset)
    tif.imwrite(out/'corrected.tif',b,photometric='minisblack')
    tif.imwrite(out/'mean.tif',(b.sum(0)/np.maximum((b>0).sum(0),1)).astype('f'))
    print('min row spacing',np.min(1+np.diff(sum(parts)[1])))
    if not full:
        from eual4_smooth import report
        report(b)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument("--edge-study",action="store_true")
    parser.add_argument('--morphology',action='store_true')
    args = parser.parse_args()
    if args.morphology:
        run(True,True,True,morphology=True)
        run(True,False,True,morphology=True)
    elif args.edge_study:
        run(False,True,True)
        run(False,False,True)
        run(True,True,True)
    else:
        run(args.full)








