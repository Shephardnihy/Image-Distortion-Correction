from eual4_motion import measure, root, out
import numpy as np
import matplotlib.pyplot as plt
import tifffile as tif

dest = root/'joint_full'
fig, axes = plt.subplots(2,4,figsize=(12,5.7),layout='constrained')
for i,(name,path) in enumerate(zip(['Input','Previous constant','Joint validation','Joint full'],
        [root/'PyImage_aligned.tif',out/'xy_1.tif',root/'joint_validation/corrected.tif',dest/'corrected.tif'])):
    a = tif.imread(path)
    assert a.shape == (29,953,981) and np.isfinite(a).all()
    d = measure(path)
    r = d-d.mean(-1,keepdims=True)
    print(name,d.std((1,2,3)),r.std((1,2,3)))
    im = axes[1,i].imshow(r[0].mean(1),extent=(62,902,29.5,.5),aspect='auto',
                          cmap='RdBu_r',vmin=-.7,vmax=.7,interpolation='nearest')
    axes[1,i].set(title=name,xlabel='Column (px)',yticks=[1,8,15,22,29])
    if i!=2:
        axes[0,i].imshow(a.mean(0)[375:525,420:570],cmap='gray',vmin=27500,vmax=40000)
        axes[0,i].set_title(name+' mean')
    axes[0,i].axis('off')
s = tif.imread(dest/'specimen.tif')
axes[0,2].imshow(s[375:525,420:570],cmap='gray',vmin=27500,vmax=40000)
axes[0,2].set_title('Learned specimen (full)')
axes[1,0].set_ylabel('Frame')
fig.colorbar(im,ax=axes[1],label='Relative X motion (px)')
fig.savefig(dest/'comparison.png',dpi=100)
