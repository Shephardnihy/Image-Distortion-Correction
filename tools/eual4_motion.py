"""Local lattice displacement from two EuAl4 Bragg phases."""
from pathlib import Path
import numpy as np
import tifffile as tif
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve

root = Path('data/EuAl4_example_1')
out = root/'smooth_xy'
g = np.array([[37,-35],[26,64]])/900
y,x = np.indices((900,900))
w = np.hanning(61).astype('f')
kernel = np.outer(w,w)[None]


def measure(path):
    a = tif.imread(path)[:,26:926,40:940].astype('f')-31000
    phases = []
    for u,v in g:
        z = a*np.exp(-2j*np.pi*(u*x+v*y)).astype('complex64')
        z = fftconvolve(z,kernel,mode='valid',axes=(1,2))[:,::15,::15]
        phases.append(np.angle(z.mean(0)*z.conj())/(2*np.pi))
    return np.einsum('ij,jtyx->ityx',np.linalg.inv(g),phases)


def analyze(d):
    r = d-d.mean(-1,keepdims=True)
    print('rms',d.std((1,2,3)), 'within row',r.std((1,2,3)))
    power = abs(np.fft.fft2(r*np.hanning(29)[None,:,None,None]*np.hanning(r.shape[-1]),axes=(1,3)))**2
    p = power[:,1:15].mean(2)
    for s in (p[:,:,-1:-12:-1],p[:,:,1:12]):
        print('power',s.sum((1,2)).round(), 'peaks', [np.add(np.unravel_index(v.argmax(),v.shape),1) for v in s])
    return r


if __name__ == '__main__':
    fields = {}
    for name,path in zip(['Input','Constant','Linear','Cubic'],[root/'PyImage_aligned.tif',*[out/f'xy_{k}.tif' for k in (1,2,4)]]):
        print(name)
        fields[name] = measure(path)
        analyze(fields[name])
    np.savez(out/'phase_motion.npz',**fields)
    for name in ('Linear','Cubic'):
        print(name,'change')
        analyze(fields[name]-fields['Constant'])

    fig, axes = plt.subplots(2,5,figsize=(14,5.2),layout='constrained',sharex=True,sharey=True)
    for col,(name,d) in enumerate([*fields.items(),('Cubic − constant',fields['Cubic']-fields['Constant'])]):
        r = d - d.mean(-1,keepdims=True)
        for row,trace in enumerate([r[0].mean(1),r[0,:,26:30].mean(1)]):
            ax = axes[row,col]
            im = ax.imshow(trace,extent=(62,902,29.5,.5),aspect='auto',vmin=-.7,vmax=.7,cmap='RdBu_r',interpolation='nearest')
            ax.set(yticks=[1,8,15,22,29],xticks=[100,450,850])
            if row==0:
                ax.set_title(name)
            else:
                ax.set_xlabel('Column (px)')
            if col==0:
                ax.set_ylabel(('All rows' if not row else 'Center strip')+'\nFrame')
    fig.colorbar(im,ax=axes,label='Relative horizontal shift (px)',shrink=.85)
    fig.savefig(out/'motion.png',dpi=100)
