"""Profile-density boundary study in simulated complex fields at 40 dB."""
import sys,os,csv,itertools,time
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,os.environ['SCAN_SRC'])
import scan_7stage_retrain as m

def run(job):
    j,side=job
    f=None if not side else (side-1)/40
    grid=m.input_grid(j,'complex',f_prior=f)
    n=grid.nx
    p=len(m._nodes(n,max(33,2*int(np.ceil(n/20))+1)))
    g=grid.stage_shape(33)[1]
    records=[]
    for rule in ['stagewise','continuous_noise']:
        sampler=m._joint_sample
        shapes=[]
        def record(*args,**kwargs):
            s=sampler(*args,**kwargs)
            shapes.append(s['history'][2]['working_shape'] if s['smoothing'] else ('',''))
            return s
        with patch.object(m,'_joint_sample',record):
            rows=m.noise_benchmark(j,trials=5,seed_base=202600,model=2,f_prior=f,snr_db=40,scan_order=1,
                                   smoothing='qr',signal_mode='legacy',joint_stopping=rule,budget_control=True,adaptive_stage3_grid=True)
        for r,fit in zip(rows,shapes,strict=True):
            records.append(dict(case=j,grid_side=n,profile_nodes=p,base_nodes=g,fit_y=fit[0],fit_x=fit[1],
                                nominal_input='native' if not side else str(side),policy=rule,smoothed=r['smoothing'] is not None,
                                **{k:r[k] for k in ['trial','seed','stages','M','N5','A5','E5','N10','A10','E10','stop','joint5','joint10','method','reference_f']}))
    return records
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        records=[r for batch in pool.map(run,itertools.product((6,9,12),(0,320,321,563))) for r in batch]
    with open('noise/grid_boundary.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(len(records))
