import csv, os, sys, time, random, json, gzip, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_info

ROOT = Path(os.environ['SCAN_SRC'])
sys.path[:0] = [str(ROOT), str(ROOT / 'results_generalization'), str(ROOT / 'results_adaptive_by_type')]
import blind_scan as sim
from rerun import load_fields


def fields():
    return load_fields(ROOT)['holdout']


def setup():
    import scan_7stage_retrain as controller
    assert Path(controller.__file__).resolve() == (ROOT / 'scan_7stage_retrain.py').resolve()
    sim.M = controller
    assert all(item['num_threads'] == 1 for item in threadpool_info() if item['user_api'] == 'blas')


def worker(job):
    p,options=job
    m=sim.M
    grid=m.ScanGrid((sim.B,sim.B),(0.,1.),(0.,1.),regression_scaling='isotropic')
    rms=sim.rms_calibration(p,grid.x)
    out=[]
    for kind in ('real','complex'):
        z=sim.noise(p,kind,grid.shape)
        truth=None
        for level,model in product(sim.LEVELS,(1,2)):
            for policy in options:
                kwargs=dict(joint_stopping=policy,adaptive_stage3_grid=(policy!='low_noise_only'),signal_mode='legacy')
                old=m._joint_sample
                meta={}
                def obs(*args,**kw):
                    scan=old(*args,**kw,**kwargs)
                    h=scan['history']
                    meta.update(rejected=sum(len(r.get('rejected_spline_degrees',())) for r in h),
                                smooth=int(scan['smoothing'] is not None),
                                density_check=int(h[-1].get('density_check',False)),
                                density_pass=h[-1].get('density_pass'),density_floor=h[-1].get('density_floor'),fit_spike=h[-1].get('fit_spike'),
                                check_spike=h[-1].get('check_spike'),
                                smooth_shape='|'.join(map(str,h[2]['working_shape'])) if scan['smoothing'] is not None else '',
                                all_methods='|'.join(r['method'] for r in h),
                                stages_M='|'.join(str(r['cum_measured']) for r in h))
                    return scan
                with patch.object(m,'_joint_sample',obs):
                    row,steps,fit,rc,obsvals=sim.blind(p,kind,model,level,grid,z,rms)
                if truth is None:
                    truth=sim.signal(p,kind,grid.x[None,:],grid.y[:,None])
                    f_ref=m.estimate_ground_truth_f_max(truth,1.,1.,.99)
                    cache={sim.B:truth}
                ix=tuple(rc.T)
                assert np.allclose(obsvals,truth[ix]+z[ix]*row['noise_rms'],rtol=0,atol=1.e-13)
                row.update(policy=policy,f_ref=f_ref,**meta)
                scored={}
                for freq,suffix in ((row['f_hat'],''),(f_ref,'_ref')):
                    for k in (5,10):
                        u=m.uniform_grid_stats(freq,row['measured'],1.,1.,k)
                        side=u['nx']
                        if side not in scored:scored[side]=sim.score(p,kind,fit,side,cache)
                        e=scored[side]
                        a=100*(1-row['measured']/u['total'])
                        assert np.isfinite(e)
                        for key,val in [('A',a),('E',e),('N',u['total']),('J',int(e<=1 and a>=50))]:
                            row[key+str(k)+suffix]=val
                del fit
                out.append(row)
    return out
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--policies',nargs='+',default=['low_noise_only','stagewise','continuous_noise'])
    parser.add_argument('--limit',type=int,default=300)
    args=parser.parse_args()
    scenes=fields()
    random.Random(2752).shuffle(scenes)
    start=time.monotonic()
    folder=Path('holdout'); folder.mkdir(exist_ok=True)
    jobs=[(p,args.policies) for p in scenes[:args.limit] if not (folder/(p['field_id']+'.json.gz')).exists()]
    with ProcessPoolExecutor(args.workers,initializer=setup) as ex:
        futures=[ex.submit(worker,j) for j in jobs]
        for n,f in enumerate(as_completed(futures),1):
            rows=f.result()
            with gzip.open(folder/(rows[0]['field_id']+'.json.gz'),'wt') as fh:
                json.dump(rows,fh,default=lambda x:x.item(),allow_nan=False)
            if n%10==0 or n==1:print(n,len(jobs),round(time.monotonic()-start,1),flush=True)
