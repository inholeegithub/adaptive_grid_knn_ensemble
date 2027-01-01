"""Repeat blind, paired acquisitions for both saved 300-scene cohorts with no tolerance override."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch

FIELDS = {
    'discovery': ('results_generalization/fields.csv', 'c70e401a7f3aa2d749196ff0ed32b87af5bcdedf9dd014036222f8637a87ddef'),
    'holdout': ('results_independent_validation/raw/fields.csv', '74be3331bda8edd444a2fcf666a5c899b2659a179451cf88f90a58464b3cd150'),
}
POLICIES = ('baseline', 'adaptive')
EXPECTED = {'real': .0075, 'complex': .003}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_fields(repo):
    cohorts = {}
    for name,(file,sha) in FIELDS.items():
        source=repo/file
        assert digest(source)==sha
        with source.open(encoding='utf-8-sig', newline='') as stream:
            specs=list(csv.DictReader(stream))
        for p in specs:
            for k in ('count','noise_seed','rep'):
                p[k]=int(p[k])
            for k in ('sigma','alpha','beta'):
                p[k]=float(p[k])
            p['centers']=json.loads(p['centers'])
        assert len(specs)==300 and len({x['block'] for x in specs})==165
        cohorts[name]=specs
    a,b=cohorts.values()
    for key in ('field_id','block','alpha','beta','noise_seed'):
        assert not {p[key] for p in a}&{p[key] for p in b}
    for p,q in zip(a,b,strict=True):
        assert all(p[k]==q[k] for k in ('count','sigma','band','location','rep'))
    return cohorts


def setup(repo,program):
    global b,scan,np
    sys.path[:0]=[str(repo/'results_generalization'),str(program)]
    import blind_scan as b
    import scan_7stage_retrain as scan
    import numpy as np
    assert Path(scan.__file__).resolve()==program/'scan_7stage_retrain.py'
    assert digest(Path(b.__file__))=='379be9ff2f7ae603067725b2534563a5ec281406c1ab93f23d4aae81b9487832'
    b.M=scan
    assert b.B==563 and b.ORDER==1 and b.LEVELS==('clean','50','40','30')
    assert scan.ADAPTIVE_TOLERANCE is None and scan.ADAPTIVE_TOLERANCE_BY_TYPE==EXPECTED
    assert scan.JOINT_STOPPING=='baseline' and scan.JOINT_ERROR==.003 and scan.NRMSE_TARGET==.01
    assert scan.FMAX_REL_TOL==.02 and scan.FMAX_BUDGET==2048 and scan.ENERGY_FRACTION==.99
    assert scan.JOINT_SMOOTHING=='qr' and scan.BUDGET_CONTROL and scan.JOINT_EARLY_LOCAL
    assert scan.JOINT_REUSE and not scan.JOINT_ADAPTIVE_ORDER and scan.TARGET_AVOIDANCE==.60
    assert all(t["num_threads"]==1 for t in b.threadpool_info() if t["user_api"]=='blas')


def pc(value):
    return None if value is None else 100*float(value)


def run_scene(cohort,scene):
    core=scan._joint_sample
    results,stages,reference=[],[],{}
    def wrapped(grid,mode,*args,**kwargs):
        assert 'adaptive_tolerance' not in kwargs
        s=core(grid,mode,*args,**kwargs,joint_stopping=policy)
        adaptive=policy=='adaptive'
        expected=EXPECTED[mode] if adaptive else None
        assert s['joint_stopping']==policy and s['adaptive_tolerance']==expected
        assert s.get('ground_truth') is None
        history=s['history']
        if adaptive:
            assert s['calibration_n']==112 and s['estimated_noise_ratio'] is not None
            tau=min(.01,float(np.hypot(expected,s['estimated_noise_ratio'])))
            assert abs(tau-s['prediction_tolerance'])<1.e-14
        else:
            assert s['validation_n']==s['calibration_n']==0 and s['prediction_tolerance']==.003
        for h in history:
            assert h['adaptive_tolerance']==expected
            v=h['validation_coords']
            assert len(v)==h['validation_n']
            if len(v):
                assert adaptive and h['frequency_change']<=.02 and 24<=len(v)<=168
                assert np.array_equal(v,h['batches'][-1])
                assert h['validation_pass']==(h['validation_nrmse']<=tau)
            log.append(dict(base_pct=pc(h['adaptive_tolerance']),tolerance_pct=pc(h['prediction_tolerance']),
                            calibration_n=h['calibration_n'],validation_n=len(v),validation_pct=pc(h['validation_nrmse']),
                            validation_pass=h['validation_pass']))
        last=history[-1]
        if s['stop_reason'] in b.GOOD:
            assert last['frequency_change']<=.02
            if adaptive:
                assert last['validation_pass'] is True
                q=last['validation_coords']
                check=scan._relative_error(s['joint_surface'](points=grid.unit_rc(q)),s['measured'][tuple(q.T)])
                assert abs(check-last['validation_nrmse'])<1e-12
        rc=s['coords']
        sites=np.ravel_multi_index(rc.T,grid.shape)
        locations.append((sites,s['measured'][tuple(rc.T)]))
        records.append(dict(base_pct=pc(s['adaptive_tolerance']),tolerance_pct=pc(s['prediction_tolerance']),
                            noise_est_pct=pc(s['estimated_noise_ratio']),calibration_n=s['calibration_n'],
                            validation_n=s['validation_n'],final_validation_pct=pc(last['validation_nrmse'])))
        return s
    for policy in POLICIES:
        locations,records,log=[],[],[]
        with patch.object(scan,'_joint_sample',wrapped):
            rows,history=b.run_field(scene)
        assert len(rows)==len(records)==len(locations)==16
        for row,metadata,(points,obs) in zip(rows,records,locations,strict=True):
            key=row['run_id']
            if policy=='baseline':
                reference[key]=(points,obs)
                shared=None
            else:
                other,values=reference[key]
                common,a,c=np.intersect1d(points,other,assume_unique=True,return_indices=True)
                assert len(common)>=81 and np.array_equal(obs[a],values[c])
                shared=len(common)
            results.append(dict(cohort=cohort,policy=policy,**row,**metadata,paired_shared=shared))
        for h,m in zip(history,log,strict=True):
            stages.append(dict(cohort=cohort,policy=policy,**h,**m))
    return results,stages


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--program',type=Path,help='Optional directory with the two updated scan sources')
    p.add_argument('--out',type=Path,required=True,help='A fresh, empty destination')
    p.add_argument('--workers',type=int,default=14)
    args=p.parse_args()
    if not __debug__:
        p.error("Enable assertions for the acquisition audit.")
    repo=args.repo.resolve()
    program=(args.program or repo).resolve()
    setup(repo,program)
    cohorts=load_fields(repo)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    hashes={p:digest(program/p) for p in ('scan_7stage_retrain.py','scan_7stage_retrain.ipynb')}
    meta=dict(program=hashes,simulator=digest(Path(b.__file__)),runner=digest(Path(__file__)),
              policies=POLICIES,base_fraction=EXPECTED,fields=FIELDS,workers=args.workers,blas_threads=1,
              levels=b.LEVELS,shape=[b.B,b.B],path='rings',max_stages=7,normal_exits=sorted(b.GOOD),
              relative_frequency_limit=.02,accuracy_pct=1.,avoidance_pct=50.,
              platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,scipy=b.scipy.__version__)
    (out/'protocol.json').write_text(json.dumps(meta,indent=2)+'\n')
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup,initargs=(repo,program)) as pool:
        for cohort,specs in cohorts.items():
            rows,stages=[],[]
            np.random.default_rng(127212).shuffle(specs)
            jobs={pool.submit(run_scene,cohort,s):s['field_id'] for s in specs}
            for i,future in enumerate(as_completed(jobs),1):
                try:
                    scans,history=future.result()
                except Exception:
                    print("Error while running",jobs[future],flush=True)
                    raise
                rows.extend(scans)
                stages.extend(history)
                if i==1 or i%20==0:
                    print(f'{cohort} {i}/300 scenes | {len(rows)} scans | {time.monotonic()-start:.1f} s',flush=True)
            assert len(rows)==len({(r['policy'],r['run_id']) for r in rows})==9600
            assert all(digest(program/k)==v for k,v in hashes.items())
            b.save(out/f'{cohort}.csv',sorted(rows,key=lambda r:(r['policy'],r['run_id'])))
            b.save(out/f'{cohort}_stages.csv',sorted(stages,key=lambda r:(r['policy'],r['run_id'],r['stage'])))
            for policy in POLICIES:
                current=[r for r in rows if r['policy']==policy]
                print(cohort,policy,'points',sum(r['measured'] for r in current),'exits',sum(r['converged'] for r in current),flush=True)


if __name__=='__main__':
    main()
