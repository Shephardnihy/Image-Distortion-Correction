"""Local agreement between registered observations, excluding each target frame."""
import torch
from torch.nn.functional import grid_sample


def leave_one_out_ncc(patches):
    # [frame, patch, pixel]
    centered = patches - patches.mean(-1, keepdim=True)
    others = (centered.sum(0) - centered) / (len(centered) - 1)
    return torch.nn.functional.cosine_similarity(centered, others, dim=-1, eps=1e-5)


def inverse_axis(mapped, target):
    # Invert a monotone piecewise-linear coordinate map.
    j = torch.searchsorted(mapped.detach(), target.contiguous()).clamp(1, mapped.size(1)-1)
    left = mapped.gather(1, j-1)
    right = mapped.gather(1, j)
    return j-1 + (target-left)/(right-left).clamp_min(1e-5)


def patch_loss(data, field, profile, allowed, rng, size=24, count=16):
    n,h,w = data.shape
    axis = torch.arange(size,device=data.device)
    def starts(limit):
        return torch.randint(8,limit-size-8,(count,1),device=data.device,generator=rng)
    y = (starts(h)+axis).expand(n,-1,-1).reshape(n,-1).float()
    x = (starts(w)+axis).expand(n,-1,-1).float()
    sy = inverse_axis(torch.arange(h,device=data.device)+field[1], y)
    j = sy.long().clamp(0,h-2)
    dx = torch.lerp(field[0].gather(1,j),field[0].gather(1,j+1),sy-j)
    target = x[:,:,None,:]-dx.view(n,count,size,1)
    sx = inverse_axis(torch.arange(w,device=data.device)+profile,target.flatten(1))
    sy = sy.view(n,-1,1).expand(-1,-1,size).reshape(n,-1)
    valid = (sy>=0)&(sy<h-1)&(sx>=0)&(sx<w-1)
    col = sx.long().clamp(0,w-2)
    valid = valid & allowed[col] & allowed[col+1]
    keep = valid.view(n,count,-1).all(2).all(0)
    grid = torch.stack((2*sx/(w-1)-1,2*sy/(h-1)-1),-1)
    patches = grid_sample(data[:,None],grid.view(n,count*size,size,2),align_corners=True)
    score = leave_one_out_ncc(patches.reshape(n,count,-1))
    return ((1-score.mean(0))*keep).sum()/keep.sum().clamp_min(1)
