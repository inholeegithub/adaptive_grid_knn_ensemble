import sys, csv, itertools, os, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,os.environ['SCAN_SRC'])
import scan_7stage_retrain as app

def evaluate(x):
    base,db,case=x
    rows=[]
    for model, rule in itertools.product((1,2),('continuous_noise',)):
        default=rule=='low_noise_only'
        trials=app.noise_benchmark(case,trials=5,seed_base=base,model=model,snr_db=db,scan_order=0 if default else 1,
                       smoothing='qr',signal_mode='legacy',joint_stopping=rule,budget_control=True,adaptive_stage3_grid=not default)
        for r in trials:
            row=dict(seed_base=base,case=case,snr_db=db,trial=r['trial'],seed=r['seed'],model=app.MODEL_NAMES[model],
                     rule=rule,readings=r['M'],stage=r['stages'],stop=r['stop'],converged=r['stop'] in ('stable','confirmed','noise confirmed'),
                     smoothed=r['smoothing'] is not None,fit=r['method'],ref_f=r['reference_f'],estimated_f=r['freq'],
                     amplitude10_pct=r['amplitude_nrmse_pct'],phase10_rad=r['phase'],pooled_checks=r['pooled_checks'])
            for k in ('5','10'):
                n,a,e=r['N'+k],r['A'+k],r['E'+k]
                assert np.isfinite(e) and abs(a-100*(1-r['M']/n))<1e-9
                row.update({'N'+k:n,'A'+k+'_pct':a,'NRMSE'+k+'_pct':e,'joint'+k:a>=50 and e<=1})
            rows.append(row)
    return rows
if __name__=='__main__':
    jobs=list(itertools.product((202600,302600,402600),(50,45,40,35,30),range(6,13)))
    start=time.monotonic()
    with open('noise/trials.csv','w',newline='') as f, ProcessPoolExecutor(int(os.environ.get('SCAN_NOISE_WORKERS','3'))) as ex:
        for i,rows in enumerate(ex.map(evaluate,jobs)):
            if i==0:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
            w.writerows(rows)
            if (i+1)%15==0:print(i+1,len(jobs),round(time.monotonic()-start,2),flush=True)
