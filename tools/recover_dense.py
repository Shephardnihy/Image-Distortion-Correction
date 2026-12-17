"""Recover and verify the exact pull maps used for the two benchmark stacks."""
from pathlib import Path
import numpy as np
import torch
import tifffile as tif
from image_distortion_correction import JointRegistration, OptimizerConfig, RegistrationConfig
from image_distortion_correction.reconstruction import wrapper_reconstruction

for name,filename in [('EuAl4_example_1','PyImage_aligned.tif'),('CsV3Sb5 LowRes','Stack.tif')]:
    root=Path('data')/name
    out=root/'timed_dense'
    a=torch.from_numpy(tif.imread(root/filename).astype('f'))[:,None]
    target=tif.imread(out/'corrected.tif')
    old=root/'PyImage_aligned_registration/Berkels_displacement.npy'
    if (out/'pull.npy').exists():
        old=out/'pull.npy'
    for reuse in [True,False]:
        if reuse and not old.exists():
            continue
        if reuse:
            u=torch.from_numpy(np.load(old))
            _,_,b=wrapper_reconstruction(a,u,return_aligned=True,batch_size=2)
        else:
            cfg=RegistrationConfig(initial_reference='mean',accumulate=False,batch_size=2,
                                   optimizer=OptimizerConfig(iterations=12))
            result=JointRegistration(cfg,device='cuda').fit(a,return_aligned=True)
            u=result.displacements.cpu()
            b=result.aligned_frames.cpu()
            del result
            torch.cuda.empty_cache()
        diff=np.mean(b[:,0].numpy()!=target)
        print(name,reuse,diff,flush=True)
        if diff==0 or not reuse:
            np.save(out/'pull.npy',u.numpy())
            (out/'replay.txt').write_text(str(diff))
            break
