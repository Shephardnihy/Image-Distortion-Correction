from eual4_motion import root, measure, np, tif, plt
from scipy.ndimage import gaussian_filter

def scores(path):
    a=tif.imread(path)
    assert a.shape==(29,953,981) and np.isfinite(a).all()
    scores=[]
    for lo,hi in [(72,98),(197,223),(332,358),(675,715)]:
        b=a[:,24:-24,lo:hi].astype('f')
        assert b.min()>0
        r=gaussian_filter(b,(0,1,1))-gaussian_filter(b,(0,4,4))
        r=r.reshape(29,-1).astype(float)
        r-=r.mean(1,keepdims=True)
        other=r.sum(0)-r
        scores.append((r*other).sum(1)/(np.linalg.norm(r,axis=1)*np.linalg.norm(other,axis=1)))
    print(path.parent.name,np.round(np.mean(scores,axis=1),4))
    return np.array(scores)

if __name__=='__main__':
    control=scores(root/'edge_control/corrected.tif')
    test=scores(root/'edge_test/corrected.tif')
    print('improved frame counts',(test>control).sum(1))
    dest=root/'edge_full'
    np.savez(dest/'strip_scores.npz',control=control,test=test)
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for i,(sub,label) in enumerate(zip(['joint_full','edge_full',''],['Previous joint INR','Joint INR + shared profile','Berkels dense'])):
        path=root/sub/('corrected.tif' if sub else 'corrected_stack.tif')
        a=tif.imread(path)
        assert a.shape==(29,953,981) and np.isfinite(a).all()
        d=measure(path)[0]
        d-=d.mean(-1,keepdims=True)
        print(label,'X RMS',d.std(),'left center right',[round(float(t.std()),3) for t in np.array_split(d.mean(1),3,axis=1)])
        ax,bot=axes[:,i]
        ax.imshow(a[:,360:500,65:205].mean(0),cmap='gray',vmin=27000,vmax=42000)
        ax.axis('off')
        ax.set_title(label)
        im=bot.imshow(d.mean(1),extent=(62,902,29.5,.5),aspect='auto',cmap='RdBu_r',vmin=-.7,vmax=.7,interpolation='nearest')
        bot.set(xlabel='Column (px)',yticks=[1,8,15,22,29])
    axes[1,0].set_ylabel('Frame')
    fig.colorbar(im,ax=axes[1],label='Relative X motion (px)')
    fig.savefig(dest/'comparison.png',dpi=100)
