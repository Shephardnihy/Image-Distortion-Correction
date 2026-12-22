"""Run matched linear drift + Fourier fits with and without db4 details."""
import csv
import numpy as np
import torch
import tifffile as tif
from scipy.ndimage import gaussian_filter, map_coordinates
from row_fourier import DATA, ROOT
from row_fourier_xy import fit
from score_row_fourier import scores

OUT = ROOT / "db4"


def db4(h, depth=5):
    # Daubechies-4 synthesis low-pass taps and quadrature mirror high-pass.
    low = np.array([.2303778133088965, .7148465705529157, .6308807679298589,
                    -.02798376941685985, -.1870348117190931, .03084138183556076,
                    .0328830116668852, -.01059740178506903])
    high = low[::-1] * (-1.)**np.arange(8)
    # Only atoms fully inside the frame. No periodic wrap or approximation band.
    scaling = np.eye(h)
    blocks = []
    for _ in range(depth):
        windows = np.lib.stride_tricks.sliding_window_view(scaling, 8, axis=0)[::2]
        blocks.append(windows @ high)
        scaling = windows @ low
    details = np.vstack(blocks)
    np.testing.assert_allclose(details @ details.T, np.eye(len(details)), atol=1e-10)
    for degree in range(4):
        assert abs(details @ np.linspace(-1, 1, h)**degree).max() < 1e-9
    return details, np.array(list(map(len, blocks)))


def run(name, file, cut, left):
    out = OUT/name
    out.mkdir(parents=True, exist_ok=True)
    a = tif.imread("data/"+file).astype("f")
    n,h,w = a.shape
    train = a[:,:,20:cut] if left else a[:,:,cut:-20]
    train = torch.tensor(gaussian_filter(train,(0,1.2,1.2)),device="cuda")
    bins = list(range(1,h//2+1))
    y,x = np.indices((h,w))
    drift = train.new_tensor(np.linalg.qr(np.c_[np.ones(h),np.arange(h)])[0].T)
    details, counts = db4(h)
    details = train.new_tensor(details)
    rows = []
    for penalty in (0, .10, .04, .25):
        label = "linear" if not penalty else f"db4_{penalty:.2f}"
        p,basis,hist = fit(train,bins,.003,drift=drift,details=details if penalty else None,
                           wave_strength=penalty)
        end = 2+2*len(bins)
        parts = []
        for sl in (slice(0,2),slice(2,end),slice(end,None)):
            part = p[:,:,sl] @ basis[sl]
            parts.append((part-part.mean(0)).cpu().numpy())
        d = sum(parts)
        spacing = 1+np.diff(d[:,1],axis=1).min()
        print(name,label,spacing,abs(d).max((0,2)),hist[::100].tolist(),flush=True)
        assert np.isfinite(d).all() and spacing > 0 and abs(d[:,0]).max() < 39
        coeff = p.cpu().numpy()
        active = np.count_nonzero(np.any(coeff[:,:,end:],axis=1))
        freq = np.count_nonzero(np.any(coeff[:,:,2:end].reshape(n,2,-1,2),axis=(0,1,3)))
        np.savez_compressed(out/(label+".npz"),dx=d[:,0],dy=d[:,1],drift=parts[0],
                            fourier=parts[1],wavelet=parts[2],coeff=coeff,counts=counts,
                            mse=hist.cpu().numpy(),lambda_f=.003,lambda_w=penalty)
        corrected = np.stack([map_coordinates(f,[y+dy[:,None],x+dx[:,None]],order=3,mode="nearest")
                              for f,(dx,dy) in zip(a,d)])
        assert np.isfinite(corrected).all()
        half,pair = scores(corrected,left)
        print(half,pair,freq,active,flush=True)
        tif.imwrite(out/(label+".tif"),corrected,photometric="minisblack")
        rows.append(dict(dataset=name,model=label,split_half=half,mean_pair=pair,
                         frequencies=freq,wave_groups=active,min_spacing=spacing))
    return rows


if __name__ == "__main__":
    rows = []
    for name,args in DATA.items():
        rows.extend(run(name,*args))
        with (OUT/"scores.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
