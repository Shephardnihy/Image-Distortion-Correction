"""Check Float32 step sensitivity on the saved stage-three fields only."""
from pathlib import Path
import time, json
import torch, numpy as np
from image_distortion_correction.bias_correction import reduce_bias
from image_distortion_correction.optimization import OptimizerConfig
p=Path("data")
x=torch.from_numpy(np.load(p/"gpu20_final.npz")["fields"]).cuda()
ref=torch.from_numpy(np.load(p/"reference20_stages.npz")["stage3_reduce_def_normalized"]*511).cuda().float()
rows=[]
for step,limit in [(1,1),(1,500),(1,500),(16384,500),(16384,500)]:
    cfg=OptimizerConfig(reference_schedule=True,line_search_trials=42,initial_step=step,iterations=limit)
    torch.cuda.synchronize()
    begin=time.perf_counter()
    v,h=reduce_bias(x,batch_size=4,optimizer=cfg,ncc="quocmesh",quadrature=True)
    torch.cuda.synchronize()
    r=dict(step=step,cap=limit,time_s=time.perf_counter()-begin,iterations=len(h.step),
           reason=h.stop_reason[0],first_energy=h.objective[0][0],last_energy=h.objective[-1][0],
           mean_magnitude=v.norm(dim=1).mean().item(),mean_difference_to_cpp=(v-ref).norm(dim=1).mean().item())
    print(r,flush=True)
    rows.append(r)
(p/"profile20/bias_probe.json").write_text(json.dumps(rows,indent=2))
