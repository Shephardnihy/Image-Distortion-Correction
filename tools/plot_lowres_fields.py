from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

out = Path('data/CsV3Sb5 LowRes/trial')
z = np.load(out / 'shared_inr_dx.npz')
total = z['dx']
parts = [np.broadcast_to(z[k], total.shape) for k in ('rigid','slow','fast','dx')]
np.testing.assert_allclose(sum(parts[:3]), total, atol=1e-5)
labels = ['Rigid translation', 'Slow displacement', 'Fast displacement', 'Total displacement']
fig, axes = plt.subplots(4, 1, figsize=(12, 9), layout='constrained', sharex=True)
for ax, field, name in zip(axes, parts, labels):
    im = ax.imshow(field, cmap='RdBu_r', vmin=-50, vmax=50, aspect='auto',
                   interpolation='nearest', extent=(-.5,1023.5,24.5,.5))
    ax.set(yticks=[1,6,12,18,24], ylabel='Frame')
    ax.set_title(name, loc='left', weight='bold')
    ax.set_title(f'RMS  {np.mean(field**2)**.5:.2f} px', loc='right', fontsize=10)
axes[-1].set(xticks=[0,128,256,384,512,640,768,896,1023], xlabel='Scan row')
fig.colorbar(im, ax=axes, label='Horizontal sampling offset (px)', shrink=.85)
fig.savefig(out/'displacement_fields.png',dpi=120)
plt.close(fig)
with PdfPages(out/'displacement_traces.pdf') as pdf:
    for start in range(0,24,4):
        fig, axes = plt.subplots(4,1, figsize=(12,9),sharex=True,layout='constrained')
        for i, ax in enumerate(axes,start):
            for field,label,color in zip(parts,labels,['#8952ab','#007d86','#e37522','#17213c']):
                ax.plot(field[i],label=label,color=color,lw=1.1,ls='--' if field is parts[0] else '-')
            ax.set(ylim=(-50,50),xlim=(0,1023),ylabel=f'Frame {i+1} (px)')
            ax.grid(alpha=.2)
        axes[0].legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1))
        axes[-1].set_xlabel('Scan row')
        pdf.savefig(fig)
        plt.close(fig)
print(total.shape,total.min(),total.max())
