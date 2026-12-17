"""Score reserved strips separately from the visual full-data comparisons."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile as tif
import matplotlib.pyplot as plt


def ncc(a, lo, hi, morph):
    roi = a[:,40:-40,lo:hi]
    assert roi.min()>0
    smooth = gaussian_filter(roi,(0,2 if morph else 1,2 if morph else 1))
    r = smooth-gaussian_filter(roi,(0,10 if morph else 4,10 if morph else 4))
    r = r.reshape(len(a),-1).astype(float)
    r -= r.mean(1,keepdims=True)
    other = r.sum(0)-r
    return (r*other).sum(1)/(np.linalg.norm(r,axis=1)*np.linalg.norm(other,axis=1))


def evaluate(morph):
    root = Path('data/CsV3Sb5 LowRes' if morph else 'data/EuAl4_example_1')
    strips = [(180,220),(390,430),(705,745)] if morph else [(72,98),(197,223),(332,358),(675,715)]
    results = {}
    for sub in [('pixel_validation' if morph else 'edge_test'),'patch_validation',
                ('joint_profile' if morph else 'edge_full'),'patch_full']:
        path = root/sub/'corrected.tif'
        if not path.exists():
            continue
        a = tif.imread(path)
        assert a.shape==((24,1024,1024) if morph else (29,953,981)) and np.isfinite(a).all()
        results[sub]=np.stack([ncc(a,l,r,morph) for l,r in strips])
        print(root.name,sub,results[sub].mean(1).round(5),flush=True)
        if morph:
            b = gaussian_filter(a[:,50:-50,705:745],(0,2,2))
            print('transition intensity RMS',np.sqrt(b.var(0).mean()))
        elif sub in ('edge_full','patch_full'):
            from eual4_motion import measure
            d = measure(path)
            print('lattice RMS',d.std((1,2,3)), 'relative', (d-d.mean(-1,keepdims=True)).std((1,2,3)))
    if 'patch_full' in results:
        np.savez(root/'patch_full/metrics.npz',**results)
        first = root/('joint_profile' if morph else 'edge_full')
        return [tif.imread(root/('Stack.tif' if morph else 'PyImage_aligned.tif')).mean(0),
                tif.imread(first/'mean.tif'),tif.imread(root/'patch_full/mean.tif')]


if __name__=='__main__':
    cs,eu = evaluate(True),evaluate(False)
    if cs and eu:
        fig, axes = plt.subplots(3,3,figsize=(10,9),layout='constrained')
        for i,label in enumerate(['Input','Pixel only','Pixel + patch NCC']):
            axes[0,i].set_title(label)
            axes[0,i].imshow(cs[i][280:630,545:945],cmap='gray',vmin=3500,vmax=44000)
            axes[1,i].imshow(gaussian_filter(cs[i],2)[400:700,100:480],cmap='gray',vmin=33000,vmax=40000)
            axes[2,i].imshow(eu[i][360:500,65:205],cmap='gray',vmin=27000,vmax=42000)
        for ax in axes.flat:
            ax.axis('off')
        fig.savefig('data/patch_comparison.png',dpi=110)
