from eual4_motion import root, measure, np, tif, plt
from scipy.ndimage import gaussian_filter

fig, axes = plt.subplots(3,3,figsize=(10,9),layout='constrained')
for col,(label,path) in enumerate(zip(['Input','Joint INR','Berkels dense'],[root/'PyImage_aligned.tif',root/'joint_full/corrected.tif',root/'corrected_stack.tif'])):
    a = tif.imread(path)[:,26:926,40:940].astype('f')
    print(label,a.shape,a.min())
    r = gaussian_filter(a,(0,1,1))-gaussian_filter(a,(0,10,10))
    r = r.reshape(len(a),-1)
    r -= r.mean(1,keepdims=True)
    other = r.sum(0)-r
    print('NCC',np.mean((r*other).sum(1)/(np.linalg.norm(r,axis=1)*np.linalg.norm(other,axis=1))))
    d = measure(path)
    residual = d-d.mean(-1,keepdims=True)
    print('total',d.std((1,2,3)),'within',residual.std((1,2,3)))
    m=a.mean(0)
    top,mid,bot=axes[:,col]
    top.imshow(m[349:499,380:530],cmap='gray',vmin=27000,vmax=42000)
    top.set_title(label+' mean')
    top.axis('off')
    spectrum = np.log10(1+abs(np.fft.fftshift(np.fft.fft2((m-m.mean())*np.outer(np.hanning(900),np.hanning(900))))))
    mid.imshow(spectrum[270:630,270:630],cmap='magma',vmin=4.4,vmax=8.4)
    mid.axis('off')
    mid.set_title('Log FFT amplitude')
    im=bot.imshow(residual[0].mean(1),extent=(62,902,29.5,.5),aspect='auto',cmap='RdBu_r',vmin=-.7,vmax=.7,interpolation='nearest')
    bot.set(xlabel='Column (px)',yticks=[1,8,15,22,29])
axes[2,0].set_ylabel('Frame')
fig.colorbar(im,ax=axes[2],label='Relative X motion (px)')
fig.savefig(root/'joint_full/dense_comparison.png',dpi=110)
