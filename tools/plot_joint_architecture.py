"""Vector architecture figure with EuAl4 data insets. Run after run_patch_study.py."""
from pathlib import Path
import numpy as np
import tifffile as tif
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch

mpl.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'DejaVu Sans',
                     'mathtext.fontset':'dejavusans'})
p=Path('data/EuAl4_example_1')
d=p/'patch_full'
out=Path('figures')
out.mkdir(exist_ok=True)
a=tif.imread(p/'PyImage_aligned.tif')
b=tif.imread(d/'corrected.tif')
s=tif.imread(d/'specimen.tif')
z=np.load(d/'fields.npz')
profile=np.load(d/'edge.npz')['profile']
u=sum(z[k] for k in ['rigid','slow','fast'])[0,0,:,None]+profile[0,None,:]
navy='#142d42'
gray='#415769'
blue='#225e9b'
green='#00796e'
orange='#a4471d'
fig=plt.figure(figsize=(12,8.6))
ax=fig.add_axes([0,0,1,1],xlim=(0,1200),ylim=(860,0))
ax.axis('off')
def txt(x,y,t,size=12,color=navy,bold=False,align='center'):
    ax.text(x,y,t,fontsize=size,color=color,weight='bold' if bold else 'normal',
            va='center',ha=align,zorder=6)
def box(x,y,w,h,face,stroke='none',r=8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',
                 facecolor=face,edgecolor=stroke,lw=1))
def arrow(x,y,X,Y,c=gray):
    ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=13,color=c,lw=1.35))
def im(a,x,y,w,lo=26500,hi=41000,cmap='gray'):
    ax.imshow(a,extent=(x,x+w,y+w,y),cmap=cmap,vmin=lo,vmax=hi,aspect='auto',zorder=3,
              interpolation='nearest')
    ax.add_patch(Rectangle((x,y),w,w,fc='none',ec='white',lw=.8,zorder=4))
def panel(y,k,title,c):
    box(24,y,30,30,c,r=5)
    txt(39,y+14,k,14,'white',True)
    txt(67,y+15,title,15,navy,True,'left')
def trace(a,x,y,w,c):
    ax.plot(np.linspace(x,x+w,len(a)),y-a/(abs(a).max()+1e-8)*20,color=c,lw=1)
def net(x,y,c):
    layers=[np.linspace(y+18,y+66,2)]+[np.linspace(y,y+84,5)]*3+[[y+42]]
    for j,ys in enumerate(layers):
        for yy in ys:
            if j:
                for py in layers[j-1]:
                    ax.plot([x+38*(j-1),x+38*j],[py,yy],lw=.58,color=c,alpha=.33)
            ax.add_patch(Circle((x+38*j,yy),5.7,fc=c,ec='white',lw=.7,zorder=5))
panel(18,'a','Displacement model',blue)
txt(1173,33,'Shared across frames, with frame-specific coefficients',11,gray,False,'right')
for j in [2,1,0]:
    im(a[j,350:490,80:220],42+j*13,90-j*12,133)
txt(120,248,'Measured frames',12,navy,True)
txt(120,272,r'$I_i(x,y)$',13)
for i,(name,detail,v) in enumerate([
    ('Rigid shift','XY offset per frame',z['rigid'][0,:,0]),
    ('Slow motion','Sine MLP · 2 layers',z['slow'][0,0]),
    ('Fast motion','Sine MLP · 4 layers',z['fast'][0,0]),
    ('Scan profile','18 cosine terms',profile[0])]):
    x=235+i*163
    box(x,67,152,157,'#edf4fb')
    txt(x+76,88,name,11.5,blue,True)
    txt(x+76,112,detail,10,gray)
    trace(v,x+12,159,128,blue)
    txt(x+76,202,['Frame','Row','Row','Column'][i],10,gray)
txt(556,246,'Slow and fast bases occupy separate frequency bands.',11,gray)
txt(556,269,'QR orthogonalization within each band',11,gray)
arrow(890,148,958,148,blue)
im(u,984,62,159,-4,4,'RdBu_r')
txt(1064,246,'Horizontal shift',12,blue,True)
txt(1064,269,'Frame 1  ·  ±4 px',10.5,gray)
box(24,291,1152,53,'#edf4fb')
txt(600,317,r'$\mathbf{u}_i(x,y)=\mathbf{d}_i+\mathbf{s}_i(y)+\mathbf{v}_i(y)+a_i H(x)\,\mathbf{e}_x$'+'      '+r'$T_i(\mathbf{r})=\mathbf{r}+\mathbf{u}_i(\mathbf{r})$',15,blue)
panel(361,'b','Pixel reconstruction',green)
panel(563,'c','Local agreement across frames',orange)
for y,c in [(461,green),(663,orange)]:
    for x,X in [(197,261),(475,547),(750,834)]:
        if not (y==663 and x==475):
            arrow(x,y,X,y,c)
txt(112,430,'Observed pixel',12,navy,True)
txt(112,464,r'$\mathbf{r}=(x,y)$',15,green)
txt(112,499,'Frame i',11,gray)
net(292,418,green)
txt(368,526,'Specimen SIREN',12,green,True)
txt(368,548,'3 hidden layers × 128',10,gray)
txt(228,439,r'$T_i$',13,green)
im(s[350:490,80:220],592,401,119)
txt(651,538,'Learned intensity',11,gray)
box(852,402,324,127,'#e8f6f2')
txt(1014,428,'Pixel loss',13,green,True)
txt(1014,464,r'$[I_i(\mathbf{r})-F_\theta(T_i(\mathbf{r}))]^2$',15,green)
txt(1014,502,'Mean over sampled pixels',11,gray)
txt(112,635,'Specimen grid',12,navy,True)
txt(112,669,r'$\mathbf{q}$',15,orange)
txt(112,702,'All frames',11,gray)
txt(228,638,r'$T_i^{-1}$',13,orange)
im(b[0,390:430,135:175],312,609,111)
txt(368,740,'Corrected patch',11,gray)
im(b[1:,390:430,135:175].mean(0),596,609,111)
txt(652,740,'Mean of other frames',11,gray)
txt(511,663,'vs.',11,orange,True)
box(852,603,324,127,'#fff1e8')
txt(1014,629,'Patch loss',13,orange,True)
txt(1014,665,r'$1-\mathrm{NCC}(P_i,\overline{P}_{-i})$',15,orange)
txt(1014,702,'24 × 24 or 40 × 40 pixels',11,gray)
box(24,773,1152,67,navy)
txt(46,806,'Joint optimization',13,'white',True,'left')
txt(704,806,r'$\mathcal{L}=\mathcal{L}_{\mathrm{pixel}}+\lambda\,\mathcal{L}_{\mathrm{patch}}+\mathcal{R}_{\mathrm{motion}}$',16,'white')
for ext in ['png','svg','pdf']:
    fig.savefig(out/('joint_architecture.'+ext),dpi=350)
fig.savefig(out/'architecture_preview.png',dpi=90)

