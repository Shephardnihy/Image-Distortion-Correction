"""Joint X/Y row fit with a common group penalty and a scan-order constraint."""
import numpy as np
import torch
import tifffile as tif
from scipy.ndimage import gaussian_filter, map_coordinates
from image_distortion_correction.row_fits import fit_xy as fit
from row_fourier import DATA, ROOT
from score_row_fourier import report

OUT = ROOT / "xy"


def run(name,file,cut,left):
    out = OUT/name
    out.mkdir(parents=True,exist_ok=True)
    a = tif.imread("data/"+file).astype("f")
    n,h,w = a.shape
    train = a[:,:,20:cut] if left else a[:,:,cut:-20]
    train = torch.tensor(gaussian_filter(train,(0,1.2,1.2)),device="cuda")
    full = list(range(1,h//2+1))
    y,x = np.indices((h,w))
    for label,bins,strength in [("four",[1,2,4,8],0),("full",full,0),
                                ("light",full,.003),("sparse",full,.01)]:
        d,amp,hist = fit(train,bins,strength)
        spacing = 1+np.diff(d[:,1],axis=1).min()
        assert spacing > 0 and np.isfinite(d).all()
        print(name,label,abs(d).max((0,2)),spacing,(amp>0).sum(),hist[::100],flush=True)
        np.savez(out/(label+".npz"),dx=d[:,0],dy=d[:,1],bins=bins,rms=amp,mse=hist,strength=strength)
        corrected = np.stack([map_coordinates(f,[y+dy[:,None],x+dx[:,None]],order=3,mode="nearest")
                              for f,(dx,dy) in zip(a,d)])
        tif.imwrite(out/(label+".tif"),corrected,photometric="minisblack")


if __name__ == "__main__":
    for name,args in DATA.items():
        run(name,*args)
    report(OUT)
