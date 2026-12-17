"""Analyze each full dense pull map independently. No fitting across datasets."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, map_coordinates
import tifffile as tif
from eual4_motion import measure


def components(u):
    t=u.mean((-2,-1),keepdims=True)
    r=u.mean(-1,keepdims=True)-t
    c=u.mean(-2,keepdims=True)-t
    return t,r,c,u-t-r-c


def values(q):
    return np.round(q,5).tolist()


def summary(u,name):
    t,r,c,e=components(u)
    energy=np.stack([np.mean(z*z,axis=(0,2,3),dtype=float) for z in [t,r,c,e]])
    print(name,'RMS xy',values(energy.sum(0)**.5),'shares',values(100*energy/energy.sum(0)),
          'joint',values(100*energy.sum(1)/energy.sum()),'2D remainder RMS',values(energy[-1]**.5))
    for dim,z in [('row',r[...,0]),('column',c[:,:,0])]:
        for i in range(2):
            v=z[:,i]-z[:,i].mean(0)
            _,s,b=np.linalg.svd(v,full_matrices=False)
            print(dim,i,'first, first three temporal components %',values(100*np.cumsum(s*s)[[0,2]]/np.sum(s*s)),
                  'first mode thirds',values(np.array([np.sum(k*k) for k in np.array_split(b[0],3)])))
    for spatial in [2,3]:
        print('step RMS',spatial,values(np.mean(np.diff(u,axis=spatial)**2,axis=(0,2,3))**.5))
    return t,r,c,e


def warp(a,u):
    y,x=np.indices(a.shape[1:],dtype='f')
    return np.stack([map_coordinates(f,[y+v,x+d],order=1) for f,(d,v) in zip(a,u)])


def corr(a):
    b=gaussian_filter(a,(0,1,1))-gaussian_filter(a,(0,10,10))
    b=b.reshape(len(b),-1)
    b-=b.mean(1,keepdims=True)
    ref=b.sum(0)-b
    return (np.sum(b*ref,1)/(np.linalg.norm(b,axis=1)*np.linalg.norm(ref,axis=1))).mean()


def plots(dest,u,parts,a,morph):
    t,r,c,e=parts
    fig,axes=plt.subplots(2,4,figsize=(13,6.2),layout='constrained')
    for j,(z,label) in enumerate(zip([u-t,r,c,e],['Total minus translation','Row component','Column component','Remaining 2D motion'])):
        for i in range(2):
            ax=axes[i,j]
            img=np.broadcast_to(z[0,i],u.shape[2:])
            lim=6 if morph else 2.5
            im=ax.imshow(img,cmap='RdBu_r',vmin=-lim,vmax=lim)
            ax.set(xticks=[],yticks=[])
            if i==0:
                ax.set_title(label)
            if j==0:
                ax.set_ylabel(['X shift','Y shift'][i])
    fig.colorbar(im,ax=axes,label='Frame 1 sampling offset (px)',shrink=.8)
    fig.savefig(dest/'components.png',dpi=106)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11,6.5),layout='constrained')
    for i in range(2):
        for j,z in enumerate([u-t,e]):
            ax=axes[i,j]
            img=np.sqrt(np.mean(z[:,i]**2,0))
            im=ax.imshow(img,cmap='magma',vmin=0,vmax=([2.5,1.5] if morph else [2.5,.65])[j])
            ax.set(xticks=[],yticks=[])
            if i==0:
                ax.set_title(['After translation removal','Remaining 2D motion'][j])
            if j==0:
                ax.set_ylabel(['X RMS','Y RMS'][i])
            if morph:
                ax.contour(gaussian_filter(a.mean(0),3),[20000],colors='white',linewidths=.65)
        ax=axes[i,2]
        z = r[:,i,:,0] if morph else c[:,i,0,:]
        k=1.2 if morph else 1.5
        q=ax.imshow(z,aspect='auto',cmap='RdBu_r',vmin=-k,vmax=k,interpolation='nearest',extent=(0,z.shape[1],len(z)+.5,.5))
        ax.set(ylabel='Frame',xlabel='Scan row' if morph else 'Column')
        if i==0:
            ax.set_title('Row component' if morph else 'Column component')
    for j in (0,1):
        fig.colorbar(axes[0,j].images[0],ax=axes[:,j],label='RMS (px)',shrink=.7)
    fig.colorbar(q,ax=axes[:,2],label='Shift (px)',shrink=.7)
    fig.savefig(dest/'rms.png',dpi=110)
    plt.close(fig)


def study(morph):
    root=Path('data')/('CsV3Sb5 LowRes' if morph else 'EuAl4_example_1')
    dest=root/'timed_dense'
    a=tif.imread(root/('Stack.tif' if morph else 'PyImage_aligned.tif')).astype('f')
    u=np.load(dest/'pull.npy')
    print(root,u.shape,'frame average RMS',values(np.mean(u.mean(0)**2,(1,2))**.5))
    t,r,c,e=summary(u,'all')
    np.savez(dest/'profiles.npz',translation=t[:,:,0,0],row=r[...,0],column=c[:,:,0])
    plots(dest,u,(t,r,c,e),a,morph)
    jac=[]
    for dx,dy in u:
        uy,ux=np.gradient(dx)
        vy,vx=np.gradient(dy)
        jac.append(((1+ux)*(1+vy)-uy*vx)[20:-20,20:-20])
    jac=np.stack(jac)
    print('jac',values(np.percentile(jac,[0,1,50,99,100])), 'negative frac',np.mean(jac<=0))
    if morph:
        ref=gaussian_filter(a.mean(0),3)
        edge=500+(ref[:,500:]<20000).argmax(1)
        x=np.arange(a.shape[2])[None,:]-edge[:,None]
        print('edge span',edge.min(),edge.max())
        for name,mask in [('interior',x<-100),('transition',abs(x)<=50),('vacuum',x>100)]:
            mask[:30]=mask[-30:]=False
            mask[:,:30]=mask[:,-30:]=False
            print(name,mask.sum(),'full xy rms',values(np.mean(u[:,:,mask]**2,(0,2),dtype=float)**.5),
                  'vs rigid',values(np.mean((u-t)[:,:,mask]**2,(0,2),dtype=float)**.5),
                  'remainder',values(np.mean(e[:,:,mask]**2,(0,2),dtype=float)**.5))
        summary(u[:,:,30:-30,50:500],'interior rectangle')
    else:
        for name,i,j in [('left',40,340),('center',340,640),('right',640,940)]:
            print(name,'2D RMS',values(np.mean(e[:,:,26:926,i:j]**2,axis=(0,2,3))**.5))
        for k,z in enumerate([r[:,0,:,0],r[:,1,:,0]]):
            power=np.mean(abs(np.fft.rfft(z*np.hanning(z.shape[-1])))**2,0)
            print('row',k,'peak bins',np.argsort(power)[-6:],'fraction > 80',power[81:].sum()/power.sum(),
                  'peak above 80',power[81:].argmax()+81)
    for name,v in [('rigid',t),('rows',t+r),('separable',t+r+c),('smooth2D',gaussian_filter(u,(0,0,3,3))),('dense',u)]:
        b=warp(a,v)
        if morph:
            roi=b[:,80:944,100:480]
            halves=[roi[k::2].mean(0) for k in range(2)]
            co=np.corrcoef([(gaussian_filter(m,3)-gaussian_filter(m,20)).ravel() for m in halves])[0,1]
            band=gaussian_filter(b[:,50:-50,540:940],(0,2,2))
            print(name,'split',co,'boundary',np.sqrt(band.var(0).mean()))
        else:
            print(name,'LOO',corr(b[:,26:926,40:940]))
        if name=='dense':
            tif.imwrite(dest/'bilinear.tif',b,photometric='minisblack')


if __name__=='__main__':
    from contextlib import redirect_stdout
    for morph,folder in enumerate(['EuAl4_example_1','CsV3Sb5 LowRes']):
        report=Path('data')/folder/'timed_dense/analysis.txt'
        with report.open('w') as f,redirect_stdout(f):
            study(bool(morph))
        print(report.read_text(),flush=True)

