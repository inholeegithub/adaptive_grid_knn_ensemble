"""Post hoc replays of adaptive false exits and the largest error. These do not change the study."""
from pathlib import Path
from unittest.mock import patch
import argparse
import audit
import validate as v


def check(repo,out):
    v.initialize(repo)
    import verify as independent
    assert v.sha(independent.__file__)==audit.VERIFY_SHA
    b,np=v.sim,v.np
    specs={p['field_id']:p for p in v.design(repo)[0]}
    runs=[r for r in audit.read(out/'raw/scans.csv') if r['policy']=='adaptive_075']
    largest=max(runs,key=lambda r:float(r['est10_E_pct']))
    failed=[r for r in runs if r['converged']=='1' and float(r['est10_E_pct'])>1]
    g=b.M.ScanGrid((b.B,b.B),(0.,1.),(0.,1.),regression_scaling='isotropic')
    results=[]
    for row in failed+([largest] if largest not in failed else []):
        p=specs[row['field_id']]
        name=row['run_id']
        kind=row['kind']
        model=int(name.split('-')[-1])
        capture={}
        spline=b.M._surface
        def build(axes,values,degree,power=False,**kwargs):
            fit=spline(axes,values,degree,power,**kwargs)
            if row==largest:
                capture[fit]=(axes,values,degree,power,kwargs)
            return fit
        def record(*args,**kwargs):
            result=v.bench.core(*args,**kwargs,joint_stopping='adaptive',adaptive_tolerance=.0075)
            capture['q']=g.unit_rc(result['history'][-1]['validation_coords'])
            return result
        with patch.object(b.M,'_surface',build),patch.object(b.M,'_joint_sample',record):
            a,h,fit,coords,obs=b.blind(p,kind,model,row['snr'],g,b.noise(p,kind,g.shape),b.rms_calibration(p,g.x))
        for key in ['route_sha256','readings_sha256','stop','method']:
            assert row[key]==a[key]
        n=int(row['est10_side'])
        target=independent.truth(p,kind,n)
        pred=fit((n,n))
        residual=abs(pred-target)**2
        E=100*np.sqrt(residual.sum()/np.sum(abs(target)**2))
        assert np.isclose(E,float(row['est10_E_pct']),rtol=1e-10,atol=1.e-9)
        peak=np.asarray(np.unravel_index(np.argmax(residual),residual.shape))/(n-1)
        q=capture['q']
        edge=np.minimum(np.linspace(0,1,n),np.linspace(1,0,n))
        region=np.minimum.outer(edge,edge)<=.05
        corners=np.maximum.outer(edge,edge)<=.01
        x,y,sign=p['centers'][0]
        r=dict(run_id=name,stage=row['stage'],end_reason=row['stop'],band=p['band'],count=p['count'],
               sigma=p['sigma'],location=p['location'],method=row['method'],points=row['measured'],
               validation_points=len(q),validation_pct=row['final_validation_pct'],tolerance_pct=row['tolerance_pct'],
               E10_pct=E,side=n,peak_x=peak[1],peak_y=peak[0],peak_abs_error=np.sqrt(residual.max()),
               peak_abs_truth=abs(target).max(),peak_abs_prediction=abs(pred).max(),
               edge5_energy_pct=100*residual[region].sum()/residual.sum(),
               corner1_energy_pct=100*residual[corners].sum()/residual.sum(),
               distance_peak_to_first_center=np.linalg.norm(peak-[y,x]),
               nearest_check_to_peak=np.linalg.norm(q-peak,axis=1).min() if len(q) else None,
               nearest_check_to_first_center=np.linalg.norm(q-[y,x],axis=1).min() if len(q) else None,
               same_tensor_cubic_E10_pct=None,tensor_max_abs=None)
        if row==largest and fit in capture:
            axes,values,degree,power,kwargs=capture[fit]
            alternative=spline(axes,values,3,power,**kwargs)((n,n))
            r.update(same_tensor_cubic_E10_pct=100*np.sqrt(np.sum(abs(alternative-target)**2)/np.sum(abs(target)**2)),
                     tensor_max_abs=np.max(abs(values)))
        results.append(r)
    b.save(out/'diagnostics.csv',results)
    print(f"Reproduced all {len(failed)} adaptive 0.75% false exits and the maximum-error case.")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args()
    if not __debug__:
        p.error('Enable assertions during analysis.')
    check(a.repo.resolve(),a.out)
