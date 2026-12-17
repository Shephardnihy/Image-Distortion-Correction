"""Residual registration experiments on fixed single-scale basis_more fits.

Coordinates are offsets to sample from corrected frames. Validation withholds
columns from the residual estimation only. Final TIFFs use one sampling of raw.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.signal import detrend
import tifffile as tif
import csv
from score_pyramid import stats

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


def warp(raw,field,profile,d,weights,*,order=1):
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
        result[i]=map_coordinates(raw[i],[sy,sx],order=order)
    return result,min_j


def validate(a,rois):
    values=[]
    for l,r in rois:
        b=a[:,40:-40,l:r]
        assert b.min()>0
        sm=gaussian_filter(b,(0,1.5,1.5))
        values.append(np.sqrt(sm.var(0).mean()))
    return values


def main():
    rows=[]
    for morph,folder in enumerate(['EuAl4_example_1','CsV3Sb5 LowRes']):
        root=Path('data')/folder
        src=root/'basis_more'
        raw=tif.imread(root/('Stack.tif' if morph else 'PyImage_aligned.tif')).astype('f')
        a=tif.imread(src/'corrected.tif')
        z=np.load(src/'fields.npz')
        field=sum(z[k] for k in ('rigid','slow','fast'))
        profile=np.load(src/'edge.npz')['profile']
        smooth=gaussian_filter(a,(0,1.6,1.6))
        rois=[(110,150),(320,360),(690,730)]
        x=np.arange(a.shape[2])
        valid=(x>45)&(x<len(x)-45)
        smooth[:,:30]=smooth[:,30:31]
        smooth[:,-30:]=smooth[:,-31:-30]
        train=valid.copy()
        for l,r in rois:
            train[l-14:r+14]=False
        baseline=validate(a,rois)
        print(folder,'baseline',baseline,flush=True)
        scores={}
        for holdout in [True,False]:
            for key,d,weights in variants(smooth,train if holdout else valid):
                b,jac=warp(raw,field,profile,d,weights)
                if holdout:
                    scores[key]=np.array(validate(b,rois))/baseline
                    print(key,'held-out ratios',scores[key],flush=True)
                    continue
                dest=root/('residual_'+key)
                dest.mkdir(exist_ok=True)
                np.savez(dest/'residual.npz',d=d,weights=weights)
                path=dest/'corrected.tif'
                tif.imwrite(path,b,photometric='minisblack')
                avg,metrics=stats(path,morph)
                tif.imwrite(dest/'mean.tif',avg.astype('f'))
                rows.append([folder,key,*metrics,*scores[key],jac])
                print(rows[-1],flush=True)
                with open('data/residual_study.csv','w',newline='') as stream:
                    csv.writer(stream).writerows([['dataset','method','correlation','Eu X RMS or Cs band fluctuation','Eu Y RMS','ratio110','ratio320','ratio690','min residual Jacobian'],*rows])


if __name__=='__main__':
    main()

