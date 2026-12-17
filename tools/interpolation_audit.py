"""Re-render the local residual using nearest sampling, and audit matched outputs."""
from residual_study import warp,stats,Path,tif,np
import matplotlib.pyplot as plt
import csv

rows=[]
for morph,name in enumerate(['EuAl4_example_1','CsV3Sb5 LowRes']):
    p=Path('data')/name
    raw=tif.imread(p/('Stack.tif' if morph else 'PyImage_aligned.tif')).astype('f')
    z=np.load(p/'basis_more/fields.npz')
    field=sum(z[k] for k in ('rigid','slow','fast'))
    profile=np.load(p/'basis_more/edge.npz')['profile']
    r=np.load(p/'residual_local/residual.npz')
    nn,_=warp(raw,field,profile,r['d'],r['weights'],order=0)
    tif.imwrite(p/'residual_local/nearest.tif',nn,photometric='minisblack')
    fig,axes=plt.subplots(2,4,figsize=(12,6),layout='constrained')
    for i,(title,path) in enumerate(zip(['Input','Expanded INR','INR + local','Dense Berkels'],
                [None,'basis_more/corrected.tif','residual_local/corrected.tif','timed_dense/bilinear.tif'])):
        stack=tif.imread(p/path) if path else raw
        mean=stack.mean(0)
        reg=mean[280:630,545:945] if morph else mean[360:500,65:205]
        axes[0,i].imshow(reg,cmap='gray',vmin=3500 if morph else 27000,vmax=44000 if morph else 42000)
        axes[0,i].set_title(title)
        if morph:
            from scipy.ndimage import gaussian_filter
            axes[1,i].imshow(gaussian_filter(mean,2)[400:700,100:480],cmap='gray',vmin=33000,vmax=40000)
        else:
            axes[1,i].imshow(mean[360:500,640:780],cmap='gray',vmin=27000,vmax=42000)
    for ax in axes.flat: ax.axis('off')
    fig.savefig(p/'residual_local/morning.png',dpi=110)
    for path in ['residual_local/nearest.tif','residual_local/corrected.tif','timed_dense/corrected.tif','timed_dense/bilinear.tif']:
        metrics=stats(p/path,morph)[1]
        rows.append([name,path,*metrics])
        print(rows[-1],flush=True)
with open('data/interpolation_audit.csv','w',newline='') as f:
    csv.writer(f).writerows([['dataset','stack','correlation','Eu X RMS or Cs boundary fluctuation','Eu Y RMS'],*rows])
