"""Recheck three extreme holdout scans with fixed noise, then change only the final spline degree offline."""
import os,sys,csv,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from builtin import app, prev, field_error
from holdout import fields as holdout_fields, sim

def trial(job):
    field,kind,level,policy,repeat=job
    p=fields[field]
    m=prev if policy=='previous' else app
    sim.M=m
    g=m.ScanGrid((sim.B,sim.B),(0.,1.),(0.,1.),regression_scaling='isotropic')
    sigma=sim.rms_calibration(p,g.x)
    z=sim.noise(p,kind,g.shape)
    sampler=m._joint_sample
    original=m._surface
    settings=dict(joint_stopping='stagewise' if policy=='paper' else 'continuous_noise',adaptive_stage3_grid=True,signal_mode='legacy') if policy!='default' else {}
    candidates={}
    captured={}
    def capture(axes,values,degree,power=False,*,cubic_backend='make_interp_spline'):
        fit=original(axes,values,degree,power,cubic_backend=cubic_backend)
        candidates[fit]=(axes,values,degree,power,cubic_backend)
        return fit
    def run(*args,**kwargs):
        s=sampler(*args,**kwargs,**settings)
        captured['map']=s['accelerated_final']
        captured['peak_obs']=np.max(np.abs(s['measured'][s['mask']]))
        return s
    with patch.object(m,'_joint_sample',run),patch.object(m,'_surface',capture):
        row,hist,fit,rc,vals=sim.blind(p,kind,1,level,g,z,sigma)
    clean=sim.signal(p,kind,g.x[None,:],g.y[:,None])
    f=m.estimate_ground_truth_f_max(clean,1.,1.,.99)
    u=m.uniform_grid_stats(f,row['measured'],1.,1.,10)
    t=g.output_grid((u['ny'],u['nx']))
    ref=sim.signal(p,kind,t.x[None,:],t.y[:,None])
    pred=fit(t.shape)
    diff=abs(pred-ref)
    i,j=np.unravel_index(np.argmax(diff),t.shape)
    if fit not in candidates:
        return None
    axes,v,chosen,power,backend=candidates[fit]
    result=dict(run_id=row['run_id'],policy=policy,rep=repeat,route=row['route_sha256'],stage=row['stage'],stop=row['stop'],
                M=row['measured'],method=row['method'],predicted_pct=row['pred_pct'],f_hat=row['f_hat'],f_ref=f,
                max_observed=captured['peak_obs'],max_input_prediction=np.max(abs(captured['map'])),
                max_true=np.max(abs(ref)),max_output_prediction=np.max(abs(pred)),max_error_x=t.x[j],max_error_y=t.y[i],
                border_5pct_sse_share=100*(1-np.sum(diff[t.ny//20:-(t.ny//20),t.nx//20:-(t.nx//20)]**2)/np.sum(diff**2)),
                E10_ref=field_error(pred,ref),degree=chosen,power=bool(power))
    for k in (3,5,7,9,13,17):
        other=original(axes,v,k,power,cubic_backend=backend)
        result['E10_degree_'+str(k)]=field_error(other(t.shape),ref)
    assert np.isclose(result['E10_ref'],result['E10_degree_'+str(chosen)])
    return result
if __name__=='__main__':
    fields={p['field_id']:p for p in holdout_fields()}
    jobs=[(n,kind,level,pol,r) for n,kind,level in [('H049','real','50'),('H042','real','clean'),('H018','complex','clean')]
          for pol in ['default','paper','adaptive'] for r in range(1,4)]
    with open('holdout/extreme_checks.csv','w',newline='') as f:
        for i,job in enumerate(jobs):
            result=trial(job)
            if not result: continue
            if i==0:
                w=csv.DictWriter(f,fieldnames=list(result));w.writeheader()
            print(job,result['method'],round(result['E10_ref'],5),flush=True)
            w.writerow(result)
