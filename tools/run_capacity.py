"""Single-scale temporal capacity ablation. Baseline is timed_single."""
from eual4_joint import run

cases = {
    'basis_wide': ((15,32),480),
    'basis_more': ((15,32),160),
    'band_wide': ((12,16),480),
}

if __name__=='__main__':
    for name,(ranks,ceiling) in cases.items():
        for morph in (False,True):
            print(name,morph,flush=True)
            run(True,True,True,morph,name,dict(ranks=ranks,ceiling=ceiling))
