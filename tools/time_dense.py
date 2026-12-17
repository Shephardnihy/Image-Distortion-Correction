"""Time full-stack registration from in-memory input through host reconstruction."""
from time import perf_counter
from pathlib import Path
import numpy as np
import torch
import tifffile as tif
from image_distortion_correction import JointRegistration, OptimizerConfig, RegistrationConfig


def dense(folder, filename):
    out=folder/'timed_dense'
    out.mkdir(exist_ok=True)
    a=tif.imread(folder/filename).astype('f')
    cfg=RegistrationConfig(initial_reference='mean',accumulate=False,batch_size=2,
                           optimizer=OptimizerConfig(iterations=12))
    torch.cuda.synchronize()
    start=perf_counter()
    result=JointRegistration(cfg,device='cuda').fit(torch.from_numpy(a[:,None]),return_aligned=True)
    b=result.aligned_frames[:,0].cpu().numpy()
    torch.cuda.synchronize()
    elapsed=perf_counter()-start
    print(folder,elapsed,flush=True)
    (out/'seconds.txt').write_text(str(elapsed))
    tif.imwrite(out/'corrected.tif',b,photometric='minisblack')


if __name__=='__main__':
    torch.randn(256,256,device='cuda').square().sum().item()
    dense(Path('data/EuAl4_example_1'),'PyImage_aligned.tif')
    dense(Path('data/CsV3Sb5 LowRes'),'Stack.tif')
