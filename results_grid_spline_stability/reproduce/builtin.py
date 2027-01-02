"""Paired simulations of the installed and previous controllers on built-in fields."""
import os, sys, gc, hashlib, time, importlib.util, csv, itertools, random, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
sys.path.insert(0,os.environ['SCAN_SRC'])
import scan_7stage_retrain as app
spec=importlib.util.spec_from_file_location('previous_scan',Path(os.environ['SCAN_PREV'])/'scan_7stage_retrain.py')
prev=importlib.util.module_from_spec(spec); sys.modules[spec.name]=prev; spec.loader.exec_module(prev)
good={'stable','confirmed','noise confirmed'}
windows={'square':((0.,1.),(0.,1.)),'16x9':((0.5-8/9,0.5+8/9),(0.,1.)),'4x6':((0.,1.),(-.25,1.25))}
policies={'previous':(0,{}),'default':(0,{}),'rings':(1,{}),
          'guard_grid':(1,dict(adaptive_stage3_grid=True)),
          'paper_off':(1,dict(joint_stopping='stagewise',adaptive_stage3_grid=False)),
          'paper':(1,dict(joint_stopping='stagewise',adaptive_stage3_grid=True)),
          'adaptive':(1,dict(joint_stopping='continuous_noise',adaptive_stage3_grid=True)),
          'auto':(1,dict(signal_mode='auto',joint_stopping='stagewise_optimized',adaptive_stage3_grid=True))}
jobs=list(itertools.product(range(1,13),('real','complex'),(1,2)))
def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def route(s):
    return digest(np.column_stack((s['coords'],s['stages'])).astype('<i4'))
def field_error(x,y):
    assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    return 100*np.linalg.norm((x-y).ravel())/np.linalg.norm(y.ravel())
def forbid(*a,**kw):
    raise AssertionError('An acquisition requested the ground truth')
def check(s):
    rc=s['coords']; n=s['n_measured']
    assert len(rc)==n==s['mask'].sum()==len(np.unique(np.ravel_multi_index(rc.T,s['grid'].shape)))
    assert sum(h['new_measured'] for h in s['history'])==n
    assert 1<=len(s['history'])<=7 and (not s['controlled'] or n<=s['budget'])
    assert np.array_equal(s['stages'],np.repeat([h['stage'] for h in s['history']],[h['new_measured'] for h in s['history']]))
def entry(j,kind,model,window,policy):
    m=prev if policy=='previous' else app
    order,kw=policies[policy]
    xr,yr=windows[window]
    g=m.input_grid(j,kind,x_range=xr,y_range=yr)
    read,_=m.make_reader(g,j,kind,settings=m.antenna_settings())
    return m,g,read,order,kw
def run(job):
    j,kind,model,window,policy=job
    m,g,read,order,kw=entry(*job)
    requests=[]
    def acquire(stage,rc):
        requests.append(rc.copy())
        return read(*g.xy(rc).T)
    with ExitStack() as stack:
        for name in ('_score_scan','_fill_reference','_reference_k10','_evaluate_k10','_audit_scan','estimate_ground_truth_f_max'):
            stack.enter_context(patch.object(m,name,forbid))
        s=m._joint_sample(g,kind,acquire,model,m.PHASE_CORRECTION,m.RBF_MEMBERS,m.ENERGY_FRACTION,order,
                          'all',None,None,m.FMAX_BUDGET,detail_analysis=False,**kw)
    check(s)
    assert 'ground_truth' not in s and np.array_equal(np.vstack(requests),s['coords'])
    n=s['n_measured']; f=s['f_max']; rc=s['coords']
    r=dict(case=j,kind=kind,model=m.MODEL_NAMES[model],window=window,policy=policy,order=order,
           rejected=sum(len(h.get('rejected_spline_degrees',())) for h in s['history']),
           rule=s['requested_joint_stopping'],
           active_rule=s['joint_stopping'],grid_adjustment=s.get('adaptive_stage3_grid',False),signal=s.get('signal_mode','legacy'),
           nx=g.nx,ny=g.ny,stage=len(s['history']),stop=s['stop_reason'],converged=s['stop_reason'] in good,readings=n,
           method=s['joint_method'],smooth=s['smoothing'] is not None,f_hat=f,route=route(s),measured_hash=digest(s['measured'][tuple(rc.T)]),
           stage_counts='|'.join(str(h['cum_measured']) for h in s['history']))
    stages=[]
    for h in s['history']:
        stages.append({**{k:r[k] for k in ('case','kind','model','window','policy')},'stage':h['stage'],'method':h['method'],
                       'added':h['new_measured'],'count':h['cum_measured'],'frequency':h['stage_fmax'],
                       'prediction_pct':100*h['check_nrmse'] if h['check_nrmse'] is not None else None,
                       'adjusted_pct':100*h['corrected_check'] if h['corrected_check'] is not None else None})
    fit=s['joint_surface']
    del s
    for k in (5,10):
        u=m.uniform_grid_stats(f,n,*g.lengths,k)
        out=g.output_grid((u['ny'],u['nx']))
        assert out.x_range==g.x_range and out.y_range==g.y_range
        ref=read(*np.meshgrid(out.x,out.y))
        pred=fit(out.shape)
        e=field_error(pred,ref)
        a=100*(1-n/u['total'])
        assert np.isclose(e,100*m._relative_error(pred,ref))
        valid=(np.abs(pred)>0)&(np.abs(ref)>0)
        r.update({'N'+str(k):u['total'],'A'+str(k):a,'E'+str(k):e,'J'+str(k):bool(e<=1 and a>=50),
                  'amplitude'+str(k)+'_pct':field_error(abs(pred),abs(ref)) if kind=='complex' else None,
                  'phase'+str(k)+'_rad':float(np.sqrt(np.mean(np.angle(pred[valid]*ref[valid].conj())**2))) if kind=='complex' else None})
    return r,stages
def api(job):
    j,kind,model,window,policy=job
    m,g,read,order,kw=entry(*job)
    row=dict(case=j,kind=kind,model=m.MODEL_NAMES[model],policy=policy)
    maps={}
    for mode,tag in [(2,'blind'),(1,'known')]:
        with ExitStack() as stack:
            if mode==2:
                for name in ('_score_scan','_fill_reference','_reference_k10','estimate_ground_truth_f_max'):
                    stack.enter_context(patch.object(m,name,forbid))
            result=m.run_configured(option=j,value_type=kind,scan_mode=mode,regression_model=model,scan_order=order,
                                    compare_refit=False,verbose=False,**kw)
        s=next(m.iter_scans(result['experiments']))[-1]
        check(s)
        assert s['has_ground_truth']==(mode==1) and ('ground_truth' in s)==(mode==1)
        row.update({tag+'_route':route(s),tag+'_readings':s['n_measured'],tag+'_stage':len(s['history']),tag+'_stop':s['stop_reason'],tag+'_freq':s['f_max']})
        for k in (5,10):
            u=m.uniform_grid_stats(s['f_max'],s['n_measured'],*g.lengths,k)
            pred=s['accelerated_k10'] if k==10 else s['joint_surface']((u['ny'],u['nx']))
            row[tag+'_A'+str(k)]=100*(1-s['n_measured']/u['total'])
            if mode==2:maps[k]=pred.copy()
            else:
                target=g.output_grid((u['ny'],u['nx']))
                ref=read(*np.meshgrid(target.x,target.y))
                row['known_E'+str(k)]=field_error(pred,ref)
                row['blind_E'+str(k)]=field_error(maps[k],ref) if maps[k].shape==ref.shape else None
                row['map_gap'+str(k)+'_pct']=field_error(maps[k],pred) if maps[k].shape==pred.shape else None
        del result,s
        gc.collect()
    for key in ('route','readings','stage','stop','freq','A5','A10'):
        row['same_'+key]=row['blind_'+key]==row['known_'+key]
    return row,[]
def process(group,workers):
    path=Path(group)
    path.mkdir(exist_ok=True)
    tags={key:['default','paper','adaptive'] for key in ['square','public','rectangles']}
    tags['square'].append('rings')
    geometries=['square'] if group!='rectangles' else ['16x9','4x6']
    tasks=[(*j,w,t) for j in jobs for w in geometries for t in tags[group]]
    random.Random(3488).shuffle(tasks)
    start=time.monotonic()
    with ProcessPoolExecutor(workers) as ex, open(path/'runs.csv','w',newline='') as f, ExitStack() as stack:
        futs=[ex.submit(api if group=='public' else run,t) for t in tasks]
        for i,ft in enumerate(as_completed(futs)):
            r,h=ft.result()
            if i==0:
                writer=csv.DictWriter(f,fieldnames=list(r))
                writer.writeheader()
                if h:
                    sw=csv.DictWriter(stack.enter_context(open(path/'stages.csv','w',newline='')),fieldnames=list(h[0]))
                    sw.writeheader()
            writer.writerow(r);f.flush()
            if h:sw.writerows(h)
            if i==0 or (i+1)%24==0:print(group,i+1,len(tasks),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['square','public','rectangles'])
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    process(args.group,args.workers)
