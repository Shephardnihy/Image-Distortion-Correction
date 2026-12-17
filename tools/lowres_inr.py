"""Run from repository root after the lowres baseline trials."""
import argparse
from pathlib import Path

import numpy as np
import tifffile as tif
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

from image_distortion_correction.shared_row import SharedRowINR


def edge(a, level):
    return (gaussian_filter(a[:, :, 500:1000], (0, 1, 6)) < level).argmax(2) + 500


def fit(a, args, monitor=None, extra=0):
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SharedRowINR(*a.shape[:2], depths=args.depths).to(device)
    e = torch.tensor(edge(a, 20000), device=device, dtype=torch.float32)
    target = e - e.mean(0)
    # Sample smoothed intensity profiles around the stack's typical boundary.
    profiles = torch.tensor(gaussian_filter(a[:, :, 500:], (0, 1, 6)),
                            device=device) / 150
    x = e.mean(0)[:, None] - 500 + torch.arange(-60, 61, 6, device=device)
    with torch.no_grad():
        model.rigid.copy_(target.mean(1, keepdim=True))
        for w, b in zip(model.weights, model.bases()):
            w.copy_(target @ b / e.shape[1])
    opt = torch.optim.Adam([
        dict(params=list(model.slow.parameters()) + list(model.fast.parameters()), lr=.0005),
        dict(params=[model.rigid, *model.weights], lr=.06)])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for step in range(args.steps + extra + 1):
        opt.zero_grad()
        dx = sum(model())
        pos = (x + dx[..., None]).clamp(0, profiles.shape[2] - 2)
        j = pos.long()
        warped = torch.lerp(profiles.gather(2, j), profiles.gather(2, j+1), pos-j)
        # Inter-frame profile and edge agreement plus within-frame contour continuity.
        contour = e - dx
        loss = ((warped - warped.mean(0)).square().mean()
                + (target - dx).square().mean()
                + .25 * contour.diff(dim=1).square().mean())
        if monitor is not None:
            monitor(step, loss.detach(), dx.detach())
        if step == args.steps + extra:
            break
        if step == args.steps:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * .1
                group["initial_lr"] = group["lr"]
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, extra)
        loss.backward()
        opt.step()
        schedule.step()
        if step in (0, args.steps-1):
            print(step, loss.item(), flush=True)
    with torch.no_grad():
        q = torch.cat(model.bases(), 1)
        print('Gram error', (q.T @ q / len(q) - torch.eye(q.shape[1], device=device)).abs().max().item())
        return [c.cpu().numpy() for c in model()]


def scores(a):
    region = a[:, 80:944, 100:480]
    halves = [region[k::2].mean(0) for k in range(2)]
    corr = np.corrcoef([(gaussian_filter(h, 3) - gaussian_filter(h, 20)).ravel()
                        for h in halves])[0, 1]
    rms = []
    for threshold in [20000, 26000]:
        e = edge(a[:, 20:-20], threshold)
        d = e - e.mean(0)
        rms.append((d - d.mean(1, keepdims=True)).std())
    return *rms, corr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--depths', type=int, nargs=2, default=[2, 4])
    parser.add_argument('--steps', type=int, default=600)
    args = parser.parse_args()
    folder = Path('data/CsV3Sb5 LowRes')
    out = folder / 'trial'
    out.mkdir(exist_ok=True)
    a = tif.imread(folder / 'Stack.tif').astype('f')
    rigid, slow, fast = fit(a, args)
    dx = rigid + slow + fast
    assert np.isfinite(dx).all()
    np.savez(out / 'shared_inr_dx.npz', rigid=rigid, slow=slow, fast=fast, dx=dx)
    y, x = np.indices(a.shape[1:])
    b = np.stack([map_coordinates(frame, [y, x + shift[:, None]], order=1)
                  for frame, shift in zip(a, dx)])
    tif.imwrite(out / 'shared_inr.tif', b, photometric='minisblack')
    mean = b.sum(0) / np.maximum((b > 0).sum(0), 1)
    tif.imwrite(out / 'shared_inr_mean.tif', mean.astype('f'))
    print('RMS20, RMS26, interior corr', scores(b))


if __name__ == '__main__':
    main()

