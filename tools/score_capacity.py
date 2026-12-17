"""FFT diagnostics for single-scale displacement bandwidth experiments."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tif
from scipy.ndimage import gaussian_filter
from scipy.signal import detrend
from score_pyramid import stats

cases = {'timed_single':'Original','basis_more':'More bases','band_wide':'Wider band','basis_wide':'Both'}
folders = [Path('data/EuAl4_example_1'),Path('data/CsV3Sb5 LowRes')]


def temporal_power(a):
    # Window each pixel trace separately, then average power, preserving incoherent phases.
    b=gaussian_filter(a[:,48:-48,48:-48].astype('f'),(0,1.5,1.5))[:,::4,::4]
    n=len(a)
    win=np.hanning(n)
    f=np.fft.rfft(detrend(b,axis=0)*win[:,None,None],axis=0)
    power=(abs(f)**2).mean((1,2))*2/(n*(win**2).sum())
    if n%2==0:
        power[-1]*=.5
    return power[1:]


def rowspectrum(field):
    v=field-field.mean(-1,keepdims=True)
    win=np.hanning(v.shape[-1])
    return (abs(np.fft.rfft(v*win,axis=-1))**2).mean((0,1))*2/(len(win)*(win**2).sum())


def bragg_phase(a):
    # Project each measured row onto two lattice reflections. No vertical averaging.
    g=np.array([[37,-35],[63,29]])/900
    x=np.arange(900)
    rows=a[:,26:926,40:940].astype('f')-31000
    z=rows @ (np.hanning(900)[:,None]*np.exp(-2j*np.pi*x[:,None]*g[:,0])).astype('complex64')
    phase=np.angle(z.mean(0)*z.conj())/(2*np.pi)
    return np.einsum('ij,nty->int',np.linalg.inv(g),phase)


def analyze():
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    report=[]
    colors=['#465369','#b65a17','#1e6dba','#008077']
    arrays={}
    for m,p in enumerate(folders):
        raw=p/('Stack.tif' if m else 'PyImage_aligned.tif')
        a=tif.imread(raw)
        if not m:
            arrays["input_bragg"]=rowspectrum(bragg_phase(a))
        ref=temporal_power(a)
        ax=axes[0,m]
        ax.semilogy(np.arange(1,len(ref)+1),ref,'o-',color='#808080',ms=3,label='Input')
        arrays[f'input_{m}']=ref
        for (key,label),color in zip(cases.items(),colors):
            d=p/key
            path=d/'corrected.tif'
            if not path.exists():
                continue
            b=tif.imread(path)
            power=temporal_power(b)
            arrays[f'{key}_frame_{m}']=power
            ax.semilogy(np.arange(1,len(ref)+1),power,'o-',color=color,ms=3,label=label)
            field=np.load(d/'fields.npz')
            v=field['slow']+field['fast']
            ps=rowspectrum(v)
            arrays[f'{key}_row_{m}']=ps
            axes[1,m].loglog(np.arange(1,301),ps[1:301],color=color,label=label,lw=1.2)
            high=np.sqrt(ps[81:].sum())
            _,scores=stats(path,m)
            phase=''
            if not m:
                spec=rowspectrum(bragg_phase(b))
                arrays[key+'_bragg']=spec
                phase=np.sqrt(spec[76:227].sum())
            line=[p.name,key,*scores,high,phase,np.sqrt(power.sum()),np.argmax(power)+1]
            report.append(line)
            print(*line,flush=True)
        ax.set(title=['EuAl₄','CsV₃Sb₅'][m]+' · frame-axis FFT',xlabel='Cycles per stack',ylabel='Mean pixel power (counts²/bin)')
        ax.legend(fontsize=8,ncol=2)
        axes[1,m].set(title='Learned row motion',xlabel='Cycles per frame',ylabel='Power (px²/bin)',ylim=(1e-10,100))
        for cutoff in [80,240]:
            axes[1,m].axvline(cutoff,ls=':',color='black',lw=.8)
    if len(report)==8:
        fig.savefig('data/capacity_fft.png',dpi=130)
        fig2,ax=plt.subplots(figsize=(10,4),layout="constrained")
        for name,color in zip(["input",*cases],["gray",*colors]):
            power=arrays[name+"_bragg"]
            freq=np.arange(len(power))*953/900
            ax.semilogy(freq,power,label=cases.get(name,"Input"),lw=1.2,c=color)
        ax.set(xlim=(80,240),ylim=(.0002,.03),xlabel="Cycles per 953 scan rows",ylabel="Mean phase-derived power (px²/bin)",
               title="EuAl₄   |   Row motion estimated from two lattice reflections")
        ax.axvline(137*953/900,ls=":",color="black",lw=.8)
        ax.legend(ncol=3)
        fig2.savefig("data/row_phase_fft.png",dpi=125)
        np.savez('data/capacity_fft.npz',**arrays)
        with open('data/capacity.csv','w',newline='') as f:
            csv.writer(f).writerows([['dataset','method','NCC','Eu x RMS or Cs boundary RMS','Eu y RMS','motion RMS above 80','Eu high band row phase RMS','temporal RMS counts','peak cycles per stack'],*report])


if __name__=='__main__':
    analyze()

