"""Collect identical-case comparisons. Recompute all pass and false-confirmation counts."""
from pathlib import Path
import os, gzip, json, re
import numpy as np
import pandas as pd

CONFIGS={'default':'low_noise_only','paper':'stagewise','adaptive':'continuous_noise'}
VERSIONS={'before':'old','checked':'new'}
GOOD={'confirmed','noise confirmed','stable'}

def read(path):
    return pd.read_csv(path,encoding='utf-8-sig',float_precision='round_trip')

def save(table,path):
    path=Path("out")/path
    path.parent.mkdir(parents=True,exist_ok=True)
    table.to_csv(path,encoding="utf-8-sig",index=False,float_format="%.16g")

def metrics(q):
    d=q.copy()
    assert (d.M>0).all() and d.stage.between(1,7).all()
    d['confirmed']=d['stop'].isin(GOOD)
    if 'converged' in d:
        assert d.converged.eq(d.confirmed).all()
    d['accurate']=True
    for k in ['5','10']:
        a,e=d['A'+k],d['E'+k]
        assert np.isfinite(e).all() and (e>=0).all()
        assert np.allclose(a,100*(1-d.M/d['N'+k]),rtol=0,atol=1.e-9)
        d['accurate'] &= e<=1
        flag=(a>=50)&(e<=1)
        if 'J'+k in d: assert d['J'+k].eq(flag).all()
        d['J'+k]=flag
        d['J'+k+'_confirmed']=d.confirmed&flag
    d['both']=d['J5']&d['J10']
    d['false_stop']=d['confirmed']&~d.accurate
    d['correct_stop']=d['confirmed']&d.accurate
    if 'rejected' in d: d['spline_guard']=d.rejected>0
    return d

def summary(d,keys):
    rows=[]
    for vals,g in d.groupby(keys,dropna=False,sort=True):
        if not isinstance(vals,tuple): vals=(vals,)
        r=dict(zip(keys,vals))
        r.update(n=len(g),M_total=g.M.sum(),M_mean=g.M.mean(),M_median=g.M.median(),
                 stage_mean=g.stage.mean(),stage_median=g.stage.median())
        for col in ('smooth','spline_guard','confirmed','correct_stop','false_stop','accurate','J5','J10','both','J5_confirmed','J10_confirmed'):
            if col not in g:continue
            r[col]=int(g[col].sum())
            r[col+'_pct']=100*r[col]/len(g)
        r['false_among_confirmed_pct']=100*r['false_stop']/r['confirmed'] if r['confirmed'] else None
        for k in ('5','10'):
            a,e=g['A'+k],g['E'+k]
            r.update({'A'+k+'_median':a.median(),'A'+k+'_mean':a.mean(),
                'NRMSE'+k+'_median':e.median(),'NRMSE'+k+'_mean':e.mean(),
                'NRMSE'+k+'_p95':e.quantile(.95),'NRMSE'+k+'_max':e.max(),
                'A'+k+'_pass':int((a>=50).sum()),'NRMSE'+k+'_pass':int((e<=1).sum())})
        rows.append(r)
    return pd.DataFrame(rows)

def compare(d,folder,keys,groups):
    d=metrics(d)
    assert not d.duplicated(['version',*keys]).any()
    save(d.sort_values(keys+['version'],ascending=[True]*len(keys)+[False]),folder+'/runs.csv')
    a,b=(d[d.version==v].set_index(keys).sort_index() for v in ('old','new'))
    assert a.index.equals(b.index) and len(a)==len(b)>0
    paired=pd.DataFrame(index=a.index)
    cols=['stage','stop','M','A5','A10','E5','E10','J5','J10','confirmed','false_stop','method','smooth','rejected']
    for c in cols:
        if c not in a:continue
        paired[c+'_old']=a[c]
        paired[c+'_new']=b[c]
    for k in ['5','10']:
        paired['same_N'+k]=a['N'+k].eq(b['N'+k])
        if folder in ['synthetic','noise','density']:assert paired['same_N'+k].all()
    for c in ('M','stage','A5','A10','E5','E10'):
        paired['delta_'+c]=b[c]-a[c]
    for c in ['route','readings_sha256','measured_hash']:
        if c in a: paired['same_'+c]=a[c]==b[c]
    paired=paired.reset_index()
    save(paired,folder+'/paired.csv')
    save(paired[paired.false_stop_old|paired.false_stop_new],folder+'/false_stops.csv')
    save(summary(d,['policy','version']),folder+'/summary.csv')
    for name,cols in groups.items():
        save(summary(d,['policy',*cols,'version']),folder+'/'+name+'.csv')
    diffs=[]
    for rule,u in paired.groupby('policy'):
        r=dict(policy=rule,n=len(u),total_old=u.M_old.sum(),total_new=u.M_new.sum(),
               saved_pct=100*(1-u.M_new.sum()/u.M_old.sum()),
               fewer=(u.delta_M<0).sum(),more=(u.delta_M>0).sum(),same=(u.delta_M==0).sum(),
               false_old_only=(u.false_stop_old&~u.false_stop_new).sum(),
               false_new_only=(~u.false_stop_old&u.false_stop_new).sum())
        for k in ('5','10'):
            o,n=u['J'+k+'_old'],u['J'+k+'_new']
            r.update({'J'+k+'_new_only':(~o&n).sum(),'J'+k+'_old_only':(o&~n).sum(),
                      'max_abs_delta_E'+k:u['delta_E'+k].abs().max()})
        if 'same_route' in u:r['same_route']=int(u.same_route.sum())
        diffs.append(r)
    save(pd.DataFrame(diffs),folder+'/changes.csv')
    return d

def basic(name):
    geom=[]
    for folder,tag in VERSIONS.items():
        d=read(Path(folder)/name/'runs.csv')
        d=d[d.policy.isin(CONFIGS)].copy()
        d['policy']=d.policy.map(CONFIGS)
        d['version']=tag
        assert len(d)==(144 if name=='square' else 288)
        geom.append(d.rename(columns={'readings':'M'}))
    table=compare(pd.concat(geom,ignore_index=True),name,['policy','window','case','kind','model'],
        {'by_type':['window','kind','model'],'by_case':['window','case'],'by_shape':['window']})
    if name=='square':
        stages=[]
        for folder,tag in VERSIONS.items():
            st=read(folder+'/square/stages.csv')
            st=st[st.policy.isin(CONFIGS)].copy()
            st['policy']=st.policy.map(CONFIGS)
            st['version']=tag
            stages.append(st)
        save(pd.concat(stages).sort_values(['case','kind','model','policy','version','stage']),name+'/stages.csv')

def noise():
    runs=[]
    for directory,label in VERSIONS.items():
        q=read(directory+'/noise/trials.csv')
        q['version']=label
        assert len(q)==2*525
        q=q.rename(columns={'rule':'policy','readings':'M','fit':'method','smoothed':'smooth'})
        for k in ['5','10']:
            q=q.rename(columns={'A'+k+'_pct':'A'+k,'NRMSE'+k+'_pct':'E'+k,'joint'+k:'J'+k})
        runs.append(q)
    compare(pd.concat(runs),'noise',['policy','case','model','snr_db','seed'],
            {'by_model':['model'],'by_snr':['model','snr_db'],'by_case':['case','model','snr_db']})

def density():
    data=[]
    for directory,label in VERSIONS.items():
        q=read(directory+'/noise/grid_boundary.csv')
        q['version']=label
        assert len(q)==120
        q=q.rename(columns={'stages':'stage','smoothed':'smooth','joint5':'J5','joint10':'J10'})
        data.append(q)
    compare(pd.concat(data),'density',['policy','case','nominal_input','seed'],
            {'by_size':['nominal_input'],'by_case':['case','nominal_input']})

def combine(directory):
    rows=[]
    for path in sorted(Path(directory+'/holdout').glob('H*.json.gz')):
        with gzip.open(path,'rt') as f: rows.extend(json.load(f))
    return pd.DataFrame(rows)

def resample(f):
    """Resample whole fields within each frequency band, retaining all 16 conditions."""
    rows=[]
    rng=np.random.default_rng(3107)
    weights=np.concatenate([rng.multinomial(100,np.full(100,.01),size=5000) for _ in range(3)],axis=1)
    for pol,g in f.groupby('policy'):
        agg=g.groupby(['version','band','field_id'])[['M','J5','J10','false_stop','confirmed']].sum()
        a,b=agg.loc['old'],agg.loc['new']
        assert a.index.equals(b.index) and len(a)==300 and g.groupby(['version','field_id']).size().eq(16).all()
        samples=[]
        for table in (a,b):
            m,j5,j10,errors,n=(np.vstack([table.sum().to_numpy(),weights@table.to_numpy()])).T
            samples.append((m,100*j5/4800,100*j10/4800,100*errors/4800,100*errors/n))
        for i,measure in enumerate(('M_saved_pct','delta_J5_pp','delta_J10_pp','delta_false_stop_pp','delta_false_among_confirmed_pp')):
            before,after=samples[0][i],samples[1][i]
            val=100*(1-after/before) if not i else after-before
            q1,q2=np.quantile(val[1:],[.025,.975])
            rows.append(dict(policy=pol,metric=measure,change=val[0],p025=q1,p975=q2,fields=300,resamples=5000))
    save(pd.DataFrame(rows),'synthetic/paired_resampling.csv')

def synthetic():
    all_rows=[]
    for directory,label in VERSIONS.items():
        u=combine(directory)
        assert u.field_id.nunique()==300 and len(u)==14400 and (u.measured==u.callback_reads).all()
        assert (u.groupby(['policy','snr','kind','model']).size()==300).all()
        assert u.policy.nunique()==3
        u['version']=label
        u=u.rename(columns={'measured':'M','route_sha256':'route'})
        all_rows.append(u)
    d=pd.concat(all_rows,ignore_index=True)
    s={}
    for key in ['A','N','E','J']:
        for k in ('5','10'):
            s[key+k]=key+k+'_estimated'
            s[key+k+'_ref']=key+k
    estimate=metrics(d)
    save(summary(estimate,['policy','version']),'synthetic/estimated_bandwidth.csv')
    f=compare(d.rename(columns=s),'synthetic',['policy','run_id'],
            {'by_type':['kind','model'],'by_snr':['snr'],'by_band':['band'],'by_case':['field_id'],
             'by_condition':['kind','model','snr'],'by_band_snr':['band','snr']})
    resample(f)
    old,new=(f[f.version==v].set_index(['policy','run_id']).sort_index() for v in ('old','new'))
    assert old.field_id.equals(new.field_id)
    for c in ('noise_rms','signal_rms','f_ref'):
        assert np.allclose(old[c],new[c],rtol=1.e-12,atol=1.e-14)
    assert (old.loc[old.route==new.route,'readings_sha256']==new.loc[old.route==new.route,'readings_sha256']).all()
    save(f[(f.version=='new') & (f.policy=='continuous_noise') & (f.density_check==1)],'synthetic/density_checks.csv')
    subgroups=[]
    for flag,mask in [('newly_smoothed',new.density_check.eq(1)),('spline_rejected',new.spline_guard)]:
        for side in (old,new):
            matched=side.loc[mask].reset_index()
            matched['selection']=flag
            subgroups.append(matched)
    matched=pd.concat(subgroups,ignore_index=True)
    save(summary(matched,['selection','policy','version']),'synthetic/affected.csv')
    save(summary(matched,['selection','policy','snr','version']),'synthetic/affected_by_snr.csv')
    triggered=new.index[new.spline_guard]
    save(pd.concat([old.loc[triggered],new.loc[triggered]]).reset_index().sort_values(['run_id','policy','version']),'synthetic/spline_checks.csv')
    records=[]
    for directory,label in VERSIONS.items():
        e=read(directory+'/holdout/extreme_checks.csv')
        e['version']=label
        e['policy']=e.policy.map(CONFIGS)
        assert (e.groupby(['run_id','policy']).route.nunique()==1).all()
        assert (e.groupby(['run_id','policy']).size()==3).all()
        part=f[f.version==label].set_index(['policy','run_id'])
        for row in e.itertuples():
            row0=part.loc[(row.policy,row.run_id)]
            assert row.route==row0.route and abs(row.M-row0.M)==0
            assert np.isclose(row.E10_ref,row0.E10,rtol=1e-6,atol=1.e-7)
        records.append(e)
    save(pd.concat(records).sort_values(['run_id','policy','rep','version']),'synthetic/edge_examples.csv')

def verify():
    k=['case','kind','model','policy']
    a=read('checked/square/runs.csv').set_index(k)
    b=read('checked/square/notebook.csv').set_index(k)
    assert len(b)==144
    cols=['route','readings','stage','stop','A5','A10']
    assert a.loc[b.index,cols].eq(b[cols]).all().all()
    save(b.reset_index(),'tests/notebook.csv')
    v=read('checked/public/runs.csv')
    assert len(v)==144 and v.filter(like='same_').all().all()
    for k in ('5','10'):
        assert ((v['blind_E'+k]<=1)==(v['known_E'+k]<=1)).all()
    save(v,'tests/reference_access.csv')
    cases=[]
    for path in sorted([*Path('release_tests').glob('*.txt'),Path('verified.log')]):
        text=path.read_text()
        match=re.search(r'Ran (\d+) tests in ([\d.]+)s',text)
        assert text.strip().endswith('OK') and match,text[-550:]
        cases.append(dict(suite=path.stem if path.stem!='verified' else 'verify_stability',passed=int(match[1]),seconds=float(match[2])))
    expected = dict(test_adaptive_stopping=10, test_benchmarks=4, test_budget=26,
                    test_continuous_noise=7, test_defaults=4, test_ranges=17,
                    test_stage_validation=6, verify_stability=8)
    if os.environ.get('SCAN_LOCAL_TESTS') == '1':
        expected.update(test_low_frequency=5, test_mode_review=8, test_next_grid=4,
                        test_signal_modes=8, test_stage3_grid=6)
    assert {c['suite']:c['passed'] for c in cases} == expected
    save(pd.DataFrame(cases),'tests/summary.csv')
    import platform,importlib.metadata
    pkgs=['numpy','scipy','matplotlib','pandas','scikit-learn','threadpoolctl','markdown','beautifulsoup4','nbformat']
    versions=[dict(component='platform',version=platform.platform()),dict(component='python',version=platform.python_version())]
    for name in pkgs:
        versions.append(dict(component=name,version=importlib.metadata.version(name)))
    save(pd.DataFrame(versions),'tests/environment.csv')

if __name__=='__main__':
    for name in ('square','rectangles'):basic(name)
    print('Built-in combinations checked')
    density()
    noise()
    print('Noise and density checked')
    synthetic()
    print('300 fields checked')
    verify()
    print('Tests checked')
