"""Residual registration experiments on fixed single-scale basis_more fits.

Coordinates are offsets to sample from corrected frames. Validation withholds
columns from the residual estimation only. Final TIFFs use one sampling of raw.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import detrend
import tifffile as tif
import csv
from score_pyramid import stats
from image_distortion_correction.residuals import variants, warp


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
