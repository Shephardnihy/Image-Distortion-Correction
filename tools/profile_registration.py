"""Standalone timings for the 20-frame benchmark. Run from the project root."""
import csv, json, time, sys
from pathlib import Path
import torch
import numpy as np
from image_distortion_correction import registration as reg, optimization as opt, bias_correction as bias
from image_distortion_correction.workflow import run_gpu
from image_distortion_correction import workflow

dest=Path('data/profile20')
dest.mkdir(exist_ok=True)
timer=time.perf_counter
rows=[]
events=[]
stage=1
def now():
    torch.cuda.synchronize()
    return timer()
def log(name,elapsed):
    events.append(dict(stage=stage,name=name,seconds=elapsed))
def timed(fn,name):
    def run(*args,**kw):
        start=now()
        out=fn(*args,**kw)
        log(name,now()-start)
        return out
    return run
for name in ('preprocess','image_pyramid','compose','registration_target','wrapper_reconstruction','restrict_field','resize_field'):
    setattr(reg,name,timed(getattr(reg,name),name))
save=workflow.save_npz
def checkpoint(path,**kw):
    global stage
    t=now()
    save(path,**kw)
    log('checkpoint' if '.stage' in path.name else 'final_archive',now()-t)
    if '.stage' in path.name:
        print('Stage',stage,'finished',round(timer()-beg,2),flush=True)
        stage+=1
workflow.save_npz=checkpoint
original=opt.minimize
smooth=opt.reference_smoother
def measured(x,objective,config,**kw):
    stats={}
    marks=[]
    caller=sys._getframe(1).f_locals
    op=caller.get('operation','shared')
    frames=caller.get('indices',())
    start=now()
    def track(fn,name):
        stats[name]=0
        def wrap(*args,**kwargs):
            stats[name]+=1
            a=torch.cuda.Event(enable_timing=True)
            b=torch.cuda.Event(enable_timing=True)
            a.record()
            result=fn(*args,**kwargs)
            b.record()
            marks.append((name,a,b))
            return result
        return wrap
    kw['value_grad']=track(kw['value_grad'],'gradient')
    opt.reference_smoother=lambda z:track(smooth(z),'smoothing')
    try:
        result=original(x,track(objective,'trial'),config,**kw)
    finally:
        opt.reference_smoother=smooth
    elapsed=now()-start
    record=dict(stage=stage,op=op,width=x.shape[-1],batch=x.shape[0],frames=str(frames),seconds=elapsed,**stats)
    for name in stats:
        record[name+'_s']=sum(a.elapsed_time(b) for k,a,b in marks if k==name)/1000
    record['other_s']=elapsed-sum(record[k+'_s'] for k in stats)
    rows.append(record)
    with (dest/'solves.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(record))
        writer.writeheader()
        writer.writerows(rows)
    return result
reg.minimize=bias.minimize=measured
torch.cuda.init()
beg=now()
manifest=run_gpu(Path('data/reference20_inputs.npz'),Path('data/reference20_cpp'),dest/'gpu.npz',weak_gradient=True,reference_schedule=True,force=True)
elapsed=now()-beg
(dest/'timings.json').write_text(json.dumps(dict(events=events,solves=rows,manifest=manifest,wall=elapsed),indent=2))
