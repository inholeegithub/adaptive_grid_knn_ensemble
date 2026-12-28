"""Replay only measured validation samples through the mode-2 instrument API."""
from run_scans import *
import traceback

def replay(root, source, dest):
    v=json.loads(source.read_text())
    q=v['summary']
    require_paper_policy(q)
    tag=dict(case=q['case'],field=q['field'],model=q['model'])
    n=q['case']
    m={v:k for k,v in s.MODEL_NAMES.items()}[q['model']]
    f=source.with_suffix('.npz')
    with np.load(f,allow_pickle=False) as arrays:
        data=dict(zip(map(tuple,arrays['coords_xy']),arrays['measured_values']))
        shape=arrays['mask'].shape
        xr,yr=arrays['x'][[0,-1]],arrays['y'][[0,-1]]
    assert len(data)==q['measurements']
    sent=[]
    def sensor(x,y):
        if (x,y) not in data:
            raise RuntimeError(f'Coordinate absent in recorded observations: {(x,y)}')
        sent.append((x,y))
        return data[x,y]
    def forbid(*a,**kw):
        raise AssertionError('No reference or simulator may be used during replay.')
    try:
        with contextlib.ExitStack() as stack:
            for k in ('make_reader','_fill_reference','_score_scan','_reference_k10','estimate_ground_truth_f_max'):
                stack.enter_context(patch.object(s,k,forbid))
            report=s.run_configured(option=n,scan_mode=2,shape=shape,x_range=xr,y_range=yr,
                value_type=q['field'],regression_model=m,regression_scaling=q.get('regression_scaling','minmax'),
                function_modes={},functions={n:dict(name=q['case_name'],measure=sensor)},compare_refit=False,verbose=False)
        [(mode,c,p,model,case,r)]=s.iter_scans(report['experiments'])
        require_paper_policy(r)
        assert mode==2 and r['joint_reuse'] and not r['has_ground_truth'] and 'ground_truth' not in r
        out=dict(**tag,completed=True,recorded_samples=len(data),samples_requested=len(sent),ref_calls=0,
                 same_solver=(r['cubic_backend']==v['trace']['joint_cubic'] and r['joint_method']==q['method']),
                 same_termination=(r['stop_reason']==q['stop'] and len(r['history'])==q['stages']),
                 same_stage_fmax=([j['stage_fmax'] for j in r['history']]==[j['f_max'] for j in v['stages']]),
                 same_stage_methods=([j['method'] for j in r['history']]==[j['method'] for j in v['stages']]),
                 same_stage_maps=([digest(j['mu_map']) for j in r['history']]==v['trace']['stage_field_sha256']),
                 same_stage_checks=([pct(j['check_nrmse']) for j in r['history']]==[j['check_nrmse_pct'] for j in v['stages']]),
                 max_check_delta_pp=max(abs(pct(a['check_nrmse'])-b['check_nrmse_pct']) for a,b in zip(r['history'][1:],v['stages'][1:])),
                 same_refit=r['refit_kind']==q['refit_kind'])
        with np.load(f,allow_pickle=False) as ref:
            out['same_sensor_order']=np.array_equal(np.asarray(sent),ref['coords_xy'])
            for k in ('coords','stages','mask','accelerated_final','accelerated_k10','prediction','prediction_k10'):
                a,b=r[k],ref[k]
                out['same_'+k]=np.array_equal(a,b)
                if k.startswith(('accelerated','prediction')):
                    out['max_abs_delta_'+k]=float(np.abs(a-b).max()) if a.shape==b.shape else None
                    out['relative_l2_'+k]=s._relative_error(a,b) if a.shape==b.shape else None
        out['same_core']=all(out['same_'+k] for k in ['sensor_order','coords','stages','mask','stage_fmax','stage_methods','termination','solver','accelerated_final','accelerated_k10'])
        out['all_exact']=all(x for k,x in out.items() if k.startswith('same_'))
        print(source.parent.name, source.stem, out['same_core'], out['all_exact'],out['max_abs_delta_accelerated_k10'],flush=True)
    except Exception as exc:
        out=dict(**tag,completed=False,recorded_samples=len(data),samples_requested=len(sent),
                 error=str(exc),cause=str(exc.__cause__),same_core=False,all_exact=False)
        print(traceback.format_exc(),flush=True)
    save_json(dest,out)

def main():
    root=Path(sys.argv[1])
    path=root/'comparison'/'replay'
    path.mkdir(exist_ok=True,parents=True)
    files=sorted((root/'with_ground_truth').glob('case_*/*.json'),key=lambda f: ('KNN' in f.stem,f.name,f.parent.name))
    for f in files:
        dest=path/(f.parent.name+'_'+f.name)
        if not dest.exists():
            replay(root,f,dest)
            gc.collect()
    print('Completed',len(list(path.glob('*.json'))),'of 48 replay checks',flush=True)
if __name__=='__main__': main()
