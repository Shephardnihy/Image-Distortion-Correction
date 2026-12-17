from pathlib import Path
import numpy as np
import tifffile as tif
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt

p = Path('data/CsV3Sb5 LowRes')
dest = p/'joint_profile'
fig, axes = plt.subplots(2,5,figsize=(14,5.6),layout='constrained')
for i,(label,file) in enumerate([
    ('Input',p/'Stack.tif'),('Row shifts',p/'joint_control/corrected.tif'),
    ('Rows + profile',dest/'corrected.tif'),('Learned specimen',dest/'specimen.tif'),
    ('Earlier edge-guided',p/'trial/line.tif'),('Berkels',p/'trial/dense.tif')]):
    a=tif.imread(file).astype('f')
    assert np.isfinite(a).all()
    if a.ndim==3:
        assert a.shape==(24,1024,1024)
        mean=a.sum(0)/np.maximum((a>0).sum(0),1)
        area=a[:,80:944,100:480]
        halves=[area[k::2].mean(0) for k in range(2)]
        corr=np.corrcoef([(gaussian_filter(h,3)-gaussian_filter(h,20)).ravel() for h in halves])[0,1]
        band=a[:,50:-50,540:940]
        assert band.min()>0
        rms=np.sqrt(gaussian_filter(band,(0,2,2)).var(0).mean())
        print(label,corr,rms)
    else:
        mean=a
    if i<5:
        for ax,img,lo,hi in [(axes[0,i],mean,3500,44000),(axes[1,i],gaussian_filter(mean,2)[400:700,100:480],33000,40000)]:
            ax.imshow(img,cmap='gray',vmin=lo,vmax=hi)
            ax.axis('off')
        axes[0,i].set_title(label)
fig.savefig(dest/'comparison.png',dpi=100)
for folder in [dest,p/'joint_control']:
    z=np.load(folder/'fields.npz')
    print(folder, np.std(z['rigid']+z['slow']+z['fast'],axis=(1,2)))
v=np.load(dest/'edge.npz')['profile']
print('profile RMS',v.std(),v.min(),v.max())
