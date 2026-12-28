"""Run the two modes independently using the installed project module."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
import sys, csv, time, re, json, gc, hashlib, platform, argparse, contextlib
from pathlib import Path
from unittest.mock import patch
from functools import wraps
from collections import Counter
import numpy as np
import scipy,threadpoolctl
import scan_7stage_retrain as s

FOLDERS={1:'with_ground_truth',2:'without_ground_truth'}


def require_paper_policy(row):
    if row.get('early_local') is not True or row.get('adaptive_order') is not False:
        raise ValueError('Expected earlier local stopping with prescribed transfer order. '
                         'Use a fresh output folder for this benchmark.')

def ident(n,typ,m):
    return f'{typ}_{s.MODEL_NAMES[m]}'

def norm(v):
    if isinstance(v,np.generic): return v.item()
    raise TypeError(str(type(v)))

def save_json(p, data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=norm,allow_nan=False)+'\n',encoding='utf-8')

def digest(a):
    a=np.asarray(a)
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()

def pct(x):
    return None if x is None else 100*float(x)

def evaluate(root,n,typ,m,mode):
    name=ident(n,typ,m)
    folder=root/FOLDERS[mode]/f'case_{n:02d}'
    folder.mkdir(exist_ok=True,parents=True)
    output=folder/(name+'.json')
    if output.exists():
        raise FileExistsError(output)
    activity={'joint_calls':0,'in_joint':False,'done':False,'extra':0}
    observed=[]
    batches=[]
    calls=Counter()
    ref_calls=('_fill_reference','_score_scan','_reference_k10','estimate_ground_truth_f_max')
    maker=s.make_reader
    sampler=s._joint_sample
    def make(*args,**kw):
        r,info=maker(*args,**kw)
        @wraps(r)
        def trace(x,y):
            q=np.broadcast(x,y).size
            if activity['in_joint']:
                observed.append(np.column_stack((x,y)))
                batches.append(q)
            else:
                assert mode==1 and activity['done'], 'off-route reference access'
                activity['extra']+=q
            return r(x,y)
        return trace,info

    def guard(key):
        fn=getattr(s,key)
        @wraps(fn)
        def check(*args,**kw):
            assert mode==1 and activity['done'] and not activity['in_joint'],key
            calls[key]+=1
            return fn(*args,**kw)
        return check

    @wraps(sampler)
    def joint(*args,**kw):
        assert not activity['in_joint'] and not activity['done'] and not calls
        activity['joint_calls']+=1
        activity['in_joint']=True
        run=sampler(*args,**kw)
        activity['in_joint']=False
        activity['done']=True
        assert np.array_equal(np.vstack(observed),run['coords_xy'])
        return run
    t=time.perf_counter()
    with contextlib.ExitStack() as stack:
        for k in ref_calls:
            stack.enter_context(patch.object(s,k,guard(k)))
        stack.enter_context(patch.object(s,'make_reader',make))
        stack.enter_context(patch.object(s,'_joint_sample',joint))
        report=s.run_configured(option=n,scan_mode=mode,shape='k20',value_type=typ,regression_model=m,
            function_modes={},functions={},compare_refit=False,verbose=False)
    elapsed=time.perf_counter()-t
    [(actual,center,policy,model_id,case,x)]=s.iter_scans(report['experiments'])
    assert (actual,center,policy,model_id,case)==(mode,2,2,m,n)
    assert activity['joint_calls']==1 and activity['done'] and x['joint_reuse'] and x['cubic_backend']=='hybrid'
    require_paper_policy(x)
    assert x['has_ground_truth']==(mode==1)
    a=x['audit']
    g=x['grid']
    t10=x['prediction_grid_k10']
    N=x['n_measured']
    rc=x['coords']
    h=x['history']
    readings=x['measured'][tuple(rc.T)]
    assert sum(batches)==len(rc)==N==x['fresh_reads']==np.count_nonzero(x['mask'])==np.unique(rc,axis=0).shape[0]
    assert np.all(x['mask'][tuple(rc.T)]) and np.all(np.isfinite(readings))
    assert np.array_equal(np.vstack([j['new_coords'] for j in h]),rc)
    assert x['grid'].shape==s.k20_shape(n,typ)
    if mode==2:
        assert not calls and not activity['extra'] and a['nrmse_k10'] is None and a['strict_pass'] is None
        assert not any(k in x for k in ('ground_truth','ground_truth_k10','f_max_truth','rmse_final_grid','rmse_k10'))
    else:
        assert all(calls[key] for key in ref_calls) and activity['extra']==x['n_reference_extra']+x['n_reference_extra_k10']
    k5=s.uniform_grid_stats(x['f_max'],N,*g.lengths,k=5)
    k10=x['grid_k10']
    key=dict(case=n,field=typ,model=x['model_name'],scan_mode=mode)
    summary=dict(**key,regression_scaling=g.regression_scaling,case_name=x['function_name'],input_ny=g.ny,input_nx=g.nx,k5_ny=k5['ny'],k5_nx=k5['nx'],
        output_ny=t10.ny,output_nx=t10.nx,measurements=N,stages=len(h),stop=x['stop_reason'],method=x['joint_method'],
        f_max=x['f_max'],f_unit='cycles/m' if n>=6 else 'cycles/unit',A5_pct=pct(k5['avoidance_ratio']),A10_pct=pct(k10['avoidance_ratio']),
        last_check_nrmse_pct=pct(h[-1]['check_nrmse']),phase_model=s.PHASE_NAMES[x['phase_info']['selected']],
        final_budget=x['budget'],refit_kind=x['refit_kind'],reader_samples=sum(batches),reference_evaluations=activity['extra'],
        early_local=x['early_local'],adaptive_order=x['adaptive_order'],local_min_stage=x['local_min_stage'],
        wall_s=elapsed)
    if mode==1:
        summary.update(input_nrmse_pct=pct(a['nrmse_final']),target_nrmse_pct=pct(a['nrmse_k10']),
            unseen_nrmse_pct=pct(a['nrmse_unseen']),reference_fmax=x['f_max_truth'],
            frequency_error_pct=x['f_max_relative_error_pct'],A10_reference_pct=a['truth_avoidance_pct'],
            strict_pass=bool(a['strict_pass']),accuracy_pass=bool(a['accuracy_pass']),frequency_pass=bool(a['frequency_pass']),
            avoidance_pass=bool(a['avoidance_pass']))
    stages=[]
    for j in h:
        n_j,f=j['cum_measured'],j['stage_fmax']
        row=dict(**key,stage=j['stage'],method=j['method'],new=j['new_measured'],cumulative=n_j,
                 checked=j['checked'],budget=j['budget'],f_max=f,frequency_change_pct=pct(j['frequency_change']),
                 check_nrmse_pct=pct(j['check_nrmse']),adjusted_check_pct=pct(j['corrected_check']),
                 A5_pct=pct(s.uniform_grid_stats(f,n_j,*g.lengths,k=5)['avoidance_ratio']),
                 A10_pct=pct(s.uniform_grid_stats(f,n_j,*g.lengths,k=10)['avoidance_ratio']))
        if mode==1: row['stage_input_nrmse_pct']=pct(s._relative_error(j['mu_map'],x['ground_truth']))
        stages.append(row)
    arrays={k:x[k] for k in ('coords','coords_xy','mask','stages','accelerated_final','accelerated_k10','prediction','prediction_k10')}
    arrays.update(measured_values=readings,x=g.x,y=g.y,x_k10=t10.x,y_k10=t10.y,
                  stage_fmax=np.array([j['stage_fmax'] for j in h]),batch_sizes=np.array(batches))
    if mode==1:
        arrays.update(ground_truth=x['ground_truth'],ground_truth_k10=x['ground_truth_k10'])
    for k,v in arrays.items():
        assert np.isfinite(v).all(),k
    trace=dict(joint_calls=activity['joint_calls'],algorithm='_joint_sample',joint_cubic=x['cubic_backend'],
        reuse=x['joint_reuse'],reader_batches=batches,reader_route_verified=True,
        reference_calls={k:calls[k] for k in ref_calls},reference_evaluations=activity['extra'],
        stage_field_sha256=[digest(j['mu_map']) for j in h],variance_sha256=digest(x['variance']),
        arrays_sha256={k:digest(v) for k,v in arrays.items()},acquisition_before_reference=True)
    np.savez_compressed(folder/(name+'.npz'),**arrays)
    save_json(output,dict(summary=summary,stages=stages,trace=trace))
    print(f"{n:02d} {name:17s} mode={mode} M={N} S={len(h)} {x['stop_reason']} {elapsed:.2f}s",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--models',nargs='+',type=int,choices=(1,2),default=[1,2])
    ap.add_argument('--cases',nargs='+',type=int,choices=s.BENCHMARK_IDS,default=list(s.BENCHMARK_IDS))
    ap.add_argument('--fields',nargs='+',choices=s.BENCHMARK_MODES,default=list(s.BENCHMARK_MODES))
    ap.add_argument('--modes',nargs='+',type=int,choices=(1,2),default=[2,1])
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    libs=threadpoolctl.threadpool_info()
    blas=[v for v in libs if v['user_api']=='blas']
    assert len(blas)>=2 and all(v['num_threads']==1 and v['internal_api']=='openblas' for v in blas)
    assert s.JOINT_CONTROL and s.JOINT_REUSE and s.JOINT_CUBIC=='hybrid'
    require_paper_policy(dict(early_local=s.JOINT_EARLY_LOCAL,adaptive_order=s.JOINT_ADAPTIVE_ORDER))
    print(sys.version,platform.platform(),np.__version__,scipy.__version__,libs,flush=True)
    for n in args.cases:
        for typ in args.fields:
            for m in args.models:
                for mode in args.modes:
                    f=args.root/FOLDERS[mode]/f'case_{n:02d}'/ident(n,typ,m)
                    if args.resume and f.with_suffix('.json').exists() and f.with_suffix('.npz').exists():
                        require_paper_policy(json.loads(f.with_suffix('.json').read_text())['summary'])
                        continue
                    evaluate(args.root,n,typ,m,mode)
                    gc.collect()
if __name__=='__main__': main()
