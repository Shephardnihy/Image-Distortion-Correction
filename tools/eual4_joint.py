"""EuAl4 joint specimen and motion fit. Default uses same held-out strips as smooth_xy."""
import argparse
from time import perf_counter
from image_distortion_correction.specimen_fit import train_base
from pathlib import Path
import numpy as np
import torch
import tifffile as tif
from scipy.ndimage import map_coordinates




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
    if timed:
        torch.cuda.synchronize()
        start = perf_counter()
    cols = np.arange(w) if full else np.r_[20:240:4,400:620:4,780:960:4]
    if paired and not full:
        cols = np.r_[0:60,110:185,235:320,370:660,730:w]
    if morphology and not full:
        cols = np.r_[0:155,245:365,455:680,770:w]
    if train_columns is not None:
        cols = np.asarray(train_columns)
    center, scale = (24000, 8000) if morphology else (31000,2500)
    model, profile_params, history = train_base(
        a, cols, center, scale, device="cuda", steps=1800 if morphology or not paired else 1200,
        edge=edge, morphology=morphology, motion_options=motion_options, study=study, verbose=True)
    if edge:
        shape, amplitude, modes = profile_params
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
    np.savez(out/'fields.npz',rigid=parts[0],slow=parts[1],fast=parts[2],loss=history)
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
