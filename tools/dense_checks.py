import numpy as np
import tifffile as tif
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from analyze_dense import components, plots
from eual4_motion import measure,root

dest=root/'timed_dense'
u=np.load(dest/'pull.npy')
t,r,c,e=components(u)
x=c[:,0,0]
h=-np.load(root/'basis_more/edge.npz')['profile']
print('dense column vs INR',np.corrcoef(x.ravel(),h.ravel())[0,1])
m=tif.imread(dest/'bilinear.tif').mean(0)[26:926,40:940]
rms=(e**2).mean((0,1))[26:926,40:940]**.5
fig,axes=plt.subplots(1,3,figsize=(10,3.6),layout='constrained')
for ax,im,label in zip(axes,[m,rms],['Aligned mean','2D remainder RMS (px)']):
    art=ax.imshow(im[340:500,340:500],cmap='gray' if ax==axes[0] else 'magma')
    ax.set_title(label)
    ax.axis('off')
    if ax==axes[1]: fig.colorbar(art,ax=ax,shrink=.7)
win=np.outer(np.hanning(900),np.hanning(900))
sr=np.abs(np.fft.fftshift(np.fft.fft2(win*(rms-gaussian_filter(rms,15)))))
axes[2].imshow(np.log1p(sr[300:600,300:600]),cmap='magma',origin='lower')
axes[2].set_title('Remainder RMS spectrum')
axes[2].axis('off')
for x,y in [(37,-35),(26,64),(63,29)]:
    dy,dx=np.indices(sr.shape)
    rr=np.hypot(dx-450-x,dy-450-y)
    print('bragg',x,y,'peak over local background',sr[rr<3].max()/np.median(sr[(rr>6)&(rr<12)]))
    for sign in (-1,1):
        axes[2].add_patch(plt.Circle((150+sign*x,150+sign*y),7,fill=False,ec='cyan',lw=.8))
fig.savefig(dest/'lattice.png',dpi=115)
for sub in ['corrected','bilinear']:
    print(sub,measure(dest/(sub+'.tif')).std((1,2,3)))
dest=root.parent/'CsV3Sb5 LowRes/timed_dense'
for sub in ['corrected','bilinear']:
    b=tif.imread(dest/(sub+'.tif'))
    roi=b[:,80:944,100:480]
    halves=[roi[k::2].mean(0) for k in range(2)]
    print(sub,np.corrcoef([(gaussian_filter(h,3)-gaussian_filter(h,20)).ravel() for h in halves])[0,1],
          np.sqrt(gaussian_filter(b[:,50:-50,540:940],(0,2,2)).var(0).mean()))
