"""Joint X/Y row fit with a common group penalty and a scan-order constraint."""
import numpy as np
import torch
import tifffile as tif
from scipy.ndimage import gaussian_filter, map_coordinates
from row_fourier import DATA, ROOT, row_basis
from score_row_fourier import report

OUT = ROOT / "xy"


def fit(a, bins, strength, *, drift=None, details=None, wave_strength=0.0):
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
    for i in range(450):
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

