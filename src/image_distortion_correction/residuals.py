"""Residual motion estimation and inversion of specimen coordinates."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates


def estimate(a, mask, sigma):
    # Fit small residual shifts by linearizing the smoothed frame around the stack mean.
    ref = a.mean(0)
    gy,gx = np.gradient(ref)
    err = ref-a
    def pool(v):
        return gaussian_filter1d((v*mask).mean(-1),sigma,axis=-1)
    xx,xy,yy = pool(gx*gx),pool(gx*gy),pool(gy*gy)
    ridge=.15*np.mean(xx+yy)
    xx+=ridge
    yy+=ridge
    det=xx*yy-xy**2
    bx,by=pool(gx*err),pool(gy*err)
    return np.stack([(bx*yy-by*xy)/det,(by*xx-bx*xy)/det])


def variants(a,train):
    h,w=a.shape[1:]
    x=np.arange(w)
    # Pair independent interleaved column groups to estimate reproducible row power.
    left,right=[estimate(a,train & ((x//32%2)==k),.6) for k in (0,1)]
    base=estimate(a,train,.6)
    f=np.fft.rfftfreq(h)*h
    ft=np.fft.rfft(base,axis=-1)
    p,q=np.fft.rfft(left,axis=-1),np.fft.rfft(right,axis=-1)
    pool=lambda v: gaussian_filter1d(v.mean(1),1.5,axis=-1)
    gain=np.clip(pool((p*q.conj()).real)/(pool((abs(p)**2+abs(q)**2)/2)+1e-9),0,1)
    # Conservative shrinkage and no additional DC translation.
    gain[:,0]=0
    soft=np.fft.irfft(ft*gain[:,None,:],n=h,axis=-1)
    yield 'target145', np.fft.irfft(ft*np.exp(-.5*((f-145)/6)**2),n=h,axis=-1),gain
    yield 'spectral',soft,gain
    yield 'temporal',gaussian_filter1d(soft,.85,axis=1),gain
    # Smooth horizontal variation by fitting overlapping Gaussian windows.
    centers=np.linspace(0,w-1,9)
    weights=np.exp(-.5*((x[None]-centers[:,None])/(w/10))**2)
    windows=np.stack([estimate(a,train*g,3.) for g in weights],axis=-1)
    yield 'local',windows,weights/weights.sum(0)


def warp(raw,field,profile,d,weights,*,order=1, offsets=None):
    # Resample original only once by composing with inverse neural map.
    n,h,w=raw.shape
    result=np.empty_like(raw)
    y,x=np.indices((h,w),dtype='f')
    rows,cols=np.arange(h),np.arange(w)
    min_j=np.inf
    for i in range(n):
        if d.ndim==4:
            u,v=np.einsum('ijk,kl->ijl',d[:,i],weights)
        else:
            u,v=d[:,i,:,None]
        # Limit local changes; shrink any frame until it is safely orientation preserving.
        scale=1.
        while True:
            yy=y+scale*v
            xx=x+scale*u
            uy,ux=np.gradient(xx)
            vy,vx=np.gradient(yy)
            jac=(ux*vy-uy*vx).min()
            if jac>.35: break
            scale*=.5
            if scale<1e-5: raise ValueError('invalid map')
        min_j=min(min_j,jac)
        sy=np.interp(yy,rows+field[1,i],rows,left=-1,right=h)
        sx=np.interp(xx-np.interp(sy,rows,field[0,i]),cols+profile[i],cols,left=-1,right=w)
        if offsets is not None:
            offsets[i,0], offsets[i,1] = sx-x, sy-y
            # Match a replay using the exported float32 offsets.
            sx = cols + offsets[i,0]
            sy = rows[:, None] + offsets[i,1]
        result[i]=map_coordinates(raw[i],[sy,sx],order=order)
    return result,min_j
