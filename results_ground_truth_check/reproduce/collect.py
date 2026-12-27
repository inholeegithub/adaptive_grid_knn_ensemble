"""Check all saved arrays and export summaries. Run after run_scans.py and replay.py."""
from run_scans import *
from itertools import product

def csvout(p,rows):
    assert rows
    p.parent.mkdir(exist_ok=True,parents=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def verify_case(root,n,typ,m):
    key=ident(n,typ,m)
    p=[root/FOLDERS[i]/f'case_{n:02d}'/key for i in (1,2)]
    docs=[json.loads(f.with_suffix('.json').read_text()) for f in p]
    details=[d['summary'] for d in docs]
    stages=[d['stages'] for d in docs]
    tr=[d['trace'] for d in docs]
    for row in details:
        require_paper_policy(row)
    a,b=details
    A,B=stages
    va,vb=tr
    assert all(t['joint_calls']==1 and t['reader_route_verified'] for t in tr)
    assert not any(vb['reference_calls'].values()) and vb['reference_evaluations']==0
    assert all(va['reference_calls'].values()) and va['reference_evaluations']>0
    assert all('stage_input_nrmse_pct' not in j for j in B)
    assert not set(['target_nrmse_pct','input_nrmse_pct','unseen_nrmse_pct','strict_pass','reference_fmax'])&set(b)
    common=dict(case=n,field=typ,model=s.MODEL_NAMES[m])
    def seq(k):
        return [z[k] for z in A]==[z[k] for z in B]
    comp=dict(**common,validation_M=a['measurements'],measurement_only_M=b['measurements'],
        validation_S=a['stages'],measurement_only_S=b['stages'],validation_stop=a['stop'],measurement_only_stop=b['stop'],
        same_controller=va['algorithm']==vb['algorithm']=='_joint_sample',
        same_backend=va['joint_cubic']==vb['joint_cubic']=='hybrid' and va['reuse']==vb['reuse']==True,
        same_model=a['model']==b['model'] and a['phase_model']==b['phase_model'],same_refit=a['refit_kind']==b['refit_kind'],
        same_batch_sizes=va['reader_batches']==vb['reader_batches'],
        same_stage_counts=all(seq(k) for k in ['stage','new','cumulative','budget','checked']),
        same_stage_methods=seq('method'),same_stage_fmax=seq('f_max'),same_stage_checks=seq('check_nrmse_pct'),
        max_check_delta_pp=max(abs(j['check_nrmse_pct']-k['check_nrmse_pct']) for j,k in zip(A[1:],B[1:])),
        same_stage_field_hashes=va['stage_field_sha256']==vb['stage_field_sha256'],
        same_stop=(a['stages'],a['stop'])==(b['stages'],b['stop']),
        same_savings=all(a[k]==b[k] for k in ('A5_pct','A10_pct')),
        validation_reference_evaluations=a['reference_evaluations'],measurement_only_reference_evaluations=b['reference_evaluations'])
    with np.load(p[0].with_suffix('.npz'),allow_pickle=False) as x,np.load(p[1].with_suffix('.npz'),allow_pickle=False) as y:
        assert set(x.files)-set(y.files)=={'ground_truth','ground_truth_k10'}
        assert all('truth' not in k for k in y.files)
        assert set(y.files)<=set(x.files)
        for q,d,t,ss in zip((x,y),details,tr,stages):
            assert all(digest(q[k])==v for k,v in t['arrays_sha256'].items())
            assert d['case']==n and d['field']==typ and d['model']==s.MODEL_NAMES[m]
            rc,xy,vals,st=q['coords'],q['coords_xy'],q['measured_values'],q['stages']
            assert np.array_equal(np.c_[q['x'][rc[:,1]],q['y'][rc[:,0]]],xy)
            assert len(vals)==len(rc)==d['measurements']==np.unique(rc,axis=0).shape[0]==q['mask'].sum()==ss[-1]['cumulative']
            assert all((st==j['stage']).sum()==j['new'] and (st<=j['stage']).sum()==j['cumulative'] for j in ss)
            assert np.isclose(d['A10_pct'],100*(1-len(rc)/q['accelerated_k10'].size))
            assert np.isclose(d['A5_pct'],100*(1-len(rc)/(d['k5_nx']*d['k5_ny'])))
        for k in ('coords','coords_xy','stages','mask','measured_values','x_k10','y_k10','accelerated_final','accelerated_k10','prediction','prediction_k10'):
            u,v=x[k],y[k]
            comp['same_'+k]=bool(np.array_equal(u,v))
            if k in ('measured_values','accelerated_final','accelerated_k10','prediction','prediction_k10'):
                comparable=u.shape==v.shape and (k!='measured_values' or comp['same_coords'])
                comp['max_abs_delta_'+k]=float(np.max(np.abs(u-v))) if comparable else None
                comp['relative_l2_delta_pct_'+k]=pct(s._relative_error(v,u)) if comparable else None
        comp['same_decisions']=all(comp['same_'+k] for k in ('controller','backend','model','refit','batch_sizes','coords','coords_xy','mask','stages','stage_counts','stage_methods','stage_fmax','stop','savings','x_k10','y_k10'))
        ref=x['ground_truth']
        kref=x['ground_truth_k10']
        assert np.isclose(a['target_nrmse_pct'],pct(s._relative_error(x['accelerated_k10'],kref)))
        assert np.isclose(a['input_nrmse_pct'],pct(s._relative_error(x['accelerated_final'],ref)))
        comp['validation_target_nrmse_pct']=a['target_nrmse_pct']
        comp['offline_only_mode2_target_nrmse_pct']=pct(s._relative_error(y['accelerated_k10'],kref)) if comp['same_x_k10'] and comp['same_y_k10'] else None
        comp['offline_only_mode2_input_nrmse_pct']=pct(s._relative_error(y['accelerated_final'],ref))
        comp['validation_input_nrmse_pct']=a['input_nrmse_pct']
        comp['offline_only_mode2_unseen_nrmse_pct']=pct(s._relative_error(y['accelerated_final'][~y['mask']],ref[~y['mask']]))
    return comp,docs

def collect(root):
    results={1:[],2:[]}
    histories={1:[],2:[]}
    comparisons=[]
    replay=[]
    for n in s.BENCHMARK_IDS:
        case=f'case_{n:02d}'
        for typ,m in product(s.BENCHMARK_MODES,s.BENCHMARK_MODELS):
            check,docs=verify_case(root,n,typ,m)
            comparisons.append(check)
            repfile=root/'comparison'/'replay'/f'{case}_{ident(n,typ,m)}.json'
            if repfile.exists():
                replay.append(json.loads(repfile.read_text()))
            for i,doc in enumerate(docs,1):
                results[i].append(doc['summary'])
                histories[i].extend(doc['stages'])
        print('verified',case,flush=True)
        for mode in (1,2):
            path=root/FOLDERS[mode]/case
            csvout(path/'summary.csv',results[mode][-4:])
            csvout(path/'stages.csv',[j for j in histories[mode] if j['case']==n])
            with (path/'measurements.csv').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f)
                w.writerow(['case','field','model','sample_number','stage','row0','col0','x','y','real','imag'])
                for typ,m in product(s.BENCHMARK_MODES,s.BENCHMARK_MODELS):
                    with np.load(path/(ident(n,typ,m)+'.npz'),allow_pickle=False) as z:
                        for k,(stage,(i,j),(x,y),v) in enumerate(zip(z['stages'],z['coords'],z['coords_xy'],z['measured_values']),1):
                            w.writerow([n,typ,s.MODEL_NAMES[m],k,stage,i,j,x,y,v.real,v.imag if typ=='complex' else ''])
    for i in (1,2):
        assert len(results[i])==48
        csvout(root/FOLDERS[i]/'summary.csv',results[i])
        csvout(root/FOLDERS[i]/'stages.csv',histories[i])
    csvout(root/'comparison'/'independent.csv',comparisons)
    if len(replay)==48:
        csvout(root/'comparison'/'replay.csv',replay)
    print('Complete:',len(comparisons),'independent pairs and',len(replay),'replays.')
    print('Same counts:',{k:sum(d[k] for d in comparisons) for k in comparisons[0] if k.startswith('same_')})
    for k in ['max_abs_delta_measured_values','relative_l2_delta_pct_accelerated_k10','max_abs_delta_accelerated_k10','max_check_delta_pp','offline_only_mode2_target_nrmse_pct']:
        v=max((d[k],d['case'],d['field'],d['model']) for d in comparisons if d[k]!=None)
        print(k,v)
    print('S totals:',[len(p) for p in histories.values()],'passed',sum(v['strict_pass'] for v in results[1]))
    print('M total:',[sum(d['measurements'] for d in v) for v in results.values()])
    if len(replay)==48:
        print('Replay',sum(v['same_core'] for v in replay),'exact core',sum(v['all_exact'] for v in replay),'exact all')
if __name__=='__main__':
    collect(Path(sys.argv[1]))
