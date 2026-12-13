from pathlib import Path
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base=Path("data")
p=base/"profile20"
d=json.loads((p/"timings.json").read_text())
rows=d["solves"]
wall=d["manifest"]["elapsed_seconds"]
def total(data,key="seconds"):
    return sum(x[key] for x in data)
def calc(data):
    return {k:total(data,k) for k in ('seconds','gradient','trial','smoothing','gradient_s','trial_s','smoothing_s','other_s')}
def by(key):
    return {str(i):calc([x for x in rows if x[key]==i]) for i in sorted(set(x[key] for x in rows))}
events=d['events']
extras={k:total([v for v in events if v['name']==k]) for k in sorted(set(x['name'] for x in events))}
gpu=[]
cpu=[]
for i in (1,2,3):
    folder=base/"reference20_cpp"/"output"/f"stage{i}"
    stamps=[(folder/"parameter-dump.txt").stat().st_mtime,
            max(x.stat().st_mtime for x in folder.glob("*/energy_09.txt")),
            (folder/"reduceDef_1.dat.bz2").stat().st_mtime,
            (folder/"average.q2bz").stat().st_mtime]
    cpu.append(np.diff(stamps).tolist())
    selected=[x for x in rows if x['stage']==i]
    gpu.append([total([x for x in selected if x['op']!='shared']),total([x for x in selected if x['op']=='shared'])])
native=np.load(base/'gpu20_final.npz')
rerun=np.load(p/'gpu.npz')
def stops(a):
    return [(l['stage'],len(l['history']['step']),l['history']['stop_reason'][0]) for l in json.loads(a['diagnostics'].item()) if l['operation']=='shared']
summary=dict(cpu=cpu,gpu=gpu,fit=wall,workflow=d['wall'],by_stage=by('stage'),by_op=by('op'),by_width=by('width'),extra=extras,
    pairwise=calc([x for x in rows if x['op']!='shared']),all=calc(rows),original_stop=stops(native),repeat_stop=stops(rerun),
    mean_field_difference=float(np.linalg.norm(native['fields']-rerun['fields'],axis=1).mean()),
    image_difference=float(np.linalg.norm(native['mean']-rerun['mean'])/np.linalg.norm(native['mean'])))
(p/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=1))
fig=plt.figure(figsize=(12.5,7.1),facecolor='#f6f8fb')
fig.text(.055,.916,"Where the registration time goes",weight='bold',size=22,color='#192c40')
fig.text(.055,.856,'20 HAADF frames  /  512 × 512 pixels  /  RTX 4080 SUPER  /  Float32',size=12,color='#49627a')
colors=['#166780','#de9143','#62855c','#8b80aa','#6f8297']
def bars(ax,labels,vals,cols,title):
    ax.set_facecolor('#f6f8fb')
    ax.barh(range(len(vals)),vals,color=cols,height=.61)
    ax.set_yticks(range(len(vals)),labels,fontsize=11)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(axis='y',length=0,pad=10)
    ax.set_title(title,loc='left',weight='bold',fontsize=13,pad=14,color='#192c40')
    ax.set_xlim(0,max(vals)*1.35)
    for i,v in enumerate(vals):
        ax.text(v+max(vals)*.025,i,f'{v:.1f} s',va='center',size=11,color='#192c40')
x=summary['by_op']
bars(fig.add_axes([.17,.24,.31,.49]),['Frame refinement','Adjacent pairs','Shared correction','Initial alignment','Other'],[x[k]['seconds'] for k in ('refinement','adjacent','shared','initial')]+[wall-total(rows)],colors,'GPU time by task')
s=summary['all']
bars(fig.add_axes([.66,.24,.31,.49]),['Trial losses','Loss + gradient','Smoothing','Solver overhead','Outside solves'],[s[k] for k in ('trial_s','gradient_s','smoothing_s','other_s')]+[wall-total(rows)],colors,'Same run by operation')
fig.text(.055,.127,f'Profiled fit  {wall:.1f} s    •    {s["trial"]:,} trial loss evaluations    •    {s["gradient"]:,} gradient evaluations',size=12,color='#192c40')
fig.text(.055,.066,'The two panels divide the same elapsed time. CUDA event intervals include dispatch gaps. Solver overhead is the residual.',size=10,color='#49627a')
fig.savefig(p/'runtime.png',dpi=150)
