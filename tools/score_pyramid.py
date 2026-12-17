"""Reference timings and registration consistency on full-data fits."""
from pathlib import Path
import csv
import numpy as np
import tifffile as tif
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from eual4_motion import measure


def stats(path,morph):
    a=tif.imread(path)
    assert a.shape==((24,1024,1024) if morph else (29,953,981))
    assert np.isfinite(a).all()
    avg=a.sum(0)/np.maximum((a>0).sum(0),1)
    if morph:
        band=gaussian_filter(a[:,50:-50,540:940],(0,2,2))
        assert band.min()>0
        roi=a[:,80:944,100:480]
        halves=[roi[k::2].mean(0) for k in (0,1)]
        corr=np.corrcoef([(gaussian_filter(m,3)-gaussian_filter(m,20)).ravel() for m in halves])[0,1]
        return avg, [corr,np.sqrt(band.var(0).mean()),'']
    roi=a[:,26:926,40:940]
    assert roi.min()>0
    d=measure(path)
    r=gaussian_filter(roi,(0,1,1))-gaussian_filter(roi,(0,10,10))
    r=r.reshape(len(r),-1)
    r-=r.mean(1,keepdims=True)
    other=r.sum(0)-r
    ncc=(r*other).sum(1)/(np.linalg.norm(r,axis=1)*np.linalg.norm(other,axis=1))
    return avg,[ncc.mean(),*d.std((1,2,3))]


if __name__=='__main__':
    fig,axes=plt.subplots(3,3,figsize=(10,9),layout='constrained')
    rows=[]
    for morph,folder in enumerate(['EuAl4_example_1','CsV3Sb5 LowRes']):
        for j,(sub,name) in enumerate(zip(['timed_single','pyramid','timed_dense'],
                                          ['Single-scale INR','Pyramid INR','Dense Berkels'])):
            p=Path('data')/folder/sub
            if not (p/'corrected.tif').exists():
                continue
            avg,values=stats(p/'corrected.tif',morph)
            rows.append([folder,name,float((p/'seconds.txt').read_text()),*values])
            print(*rows[-1],flush=True)
            if not morph:
                axes[0,j].imshow(avg[360:500,65:205],cmap='gray',vmin=27000,vmax=42000)
                axes[0,j].set_title(name)
            else:
                axes[1,j].imshow(avg[280:630,545:945],cmap='gray',vmin=3500,vmax=44000)
                axes[2,j].imshow(gaussian_filter(avg,2)[400:700,100:480],cmap='gray',vmin=33000,vmax=40000)
    if len(rows)==6:
        for ax in axes.flat:
            ax.axis('off')
        fig.savefig('data/pyramid_comparison.png',dpi=110)
        with open('data/pyramid_scores.csv','w',newline='') as f:
            csv.writer(f).writerows([['dataset','method','seconds','NCC (Eu LOO, Cs split)','Eu X RMS px or Cs transition RMS counts','Eu Y RMS px'],*rows])
