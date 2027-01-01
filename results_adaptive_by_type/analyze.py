"""Check each blind scan against its original fixed-threshold run and compare the two policies."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd

RULES=('baseline','adaptive')
COHORTS=('discovery','holdout')
DRAWS=10000
SEED=614807
N=4800


def load(path):
    return pd.read_csv(path,float_precision='round_trip',low_memory=False,encoding='utf-8-sig')


def save(rows,path):
    pd.DataFrame(rows).to_csv(path,encoding='utf-8-sig',index=False,float_format='%.12g')


def historical(repo,cohort):
    """Select the earlier explicit-tolerance runs for the comparison archive."""
    if cohort=='discovery':
        root=repo/'results_adaptive_stopping/raw'
        prior={name:load(root/f'{name}.csv') for name in ('baseline','adaptive_030','adaptive_075')}
    else:
        all_prior=load(repo/'results_independent_validation/raw/scans.csv')
        prior={key:x for key,x in all_prior.groupby('policy')}
    ref=prior['baseline']
    real=prior['adaptive_075'].query("kind == 'real'")
    complex_fields=prior['adaptive_030'].query("kind == 'complex'")
    return [x.sort_values('run_id').reset_index(drop=True) for x in (ref,pd.concat([real,complex_fields]))]


def export_controls(repo, target):
    """Archive only the columns and reference runs needed for the paired comparison."""
    columns=['run_id','kind','measured','route_sha256','readings_sha256','stop','stage','f_hat',
             'est5_joint','est10_joint','est5_E_pct','est10_E_pct','ref5_E_pct','ref10_E_pct']
    parts=[]
    for cohort in COHORTS:
        for rule,frame in zip(RULES,historical(repo,cohort),strict=True):
            assert len(frame)==N and frame.run_id.is_unique
            parts.append(frame[columns].assign(cohort=cohort,policy=rule))
    pd.concat(parts,ignore_index=True).to_csv(target,index=False,lineterminator='\n',
        compression={'method':'gzip','mtime':0,'compresslevel':9})


def controls(repo,cohort):
    path=repo/'results_adaptive_by_type/raw/explicit_controls.csv.gz'
    if not path.exists():
        return historical(repo,cohort)
    table=load(path)
    subset=table[table.cohort.eq(cohort)]
    assert len(table)==4*N and not table.duplicated(['cohort','policy','run_id']).any()
    return [subset[subset.policy.eq(rule)].sort_values('run_id').reset_index(drop=True) for rule in RULES]


def verify(out,cohort):
    runs=load(out/'raw'/f'{cohort}.csv')
    stages=load(out/'raw'/f'{cohort}_stages.csv')
    assert runs.cohort.eq(cohort).all() and stages.cohort.eq(cohort).all()
    keys=['policy','run_id']
    assert not runs.duplicated(keys).any() and not stages.duplicated(keys+['stage']).any()
    assert len(runs)==2*N and set(runs.policy)==set(RULES)
    assert len(stages)==runs.stage.sum()
    assert runs.groupby(['policy','field_id','kind','snr','model']).size().eq(1).all()
    assert runs.groupby(['policy','kind','snr','model']).size().eq(300).all()
    assert runs.groupby(['policy','field_id']).size().eq(16).all()
    assert runs.callback_reads.eq(runs.measured).all() and runs.same_shared_values.eq(1).all()
    assert runs.converged.eq(runs.stop.isin(['stable','confirmed','noise confirmed'])).all()
    assert runs[runs.converged.eq(1)].change_pct.le(2.+1e-12).all()
    stages.sort_values(keys+['stage'],inplace=True)
    groups=stages.groupby(keys)
    last=stages.drop_duplicates(keys,keep='last').set_index(keys).sort_index()
    ordered=runs.set_index(keys).sort_index()
    assert (groups.cumcount()+1).eq(stages.stage).all() and stages.stage.between(1,7).all()
    assert groups.new.cumsum().eq(stages.cumulative).all()
    assert last.index.equals(ordered.index)
    for a,b in [('stage','stage'),('cumulative','measured'),('frequency','f_hat')]:
        assert last[a].eq(ordered[b]).all()
    for col in ['validation_n','calibration_n']:
        assert groups[col].sum().eq(ordered[col]).all()
    for key,f in [('est','f_hat'),('ref','f_star')]:
        for k in (5,10):
            prefix=key+str(k)+'_'
            side=1+np.ceil(2*k*runs[f])
            points=side**2
            assert side.eq(runs[prefix+'side']).all() and points.eq(runs[prefix+'N']).all()
            assert np.allclose(100*(1-runs.measured/points),runs[prefix+'A_pct'],rtol=0.,atol=1.e-11)
            error=runs[prefix+'E_pct']
            assert np.isfinite(error).all() and error.ge(0).all()
            assert ((2*runs.measured<=points)&(error<=1.)).eq(runs[prefix+'joint']).all()
        assert (runs[key+'5_joint']*runs[key+'10_joint']).eq(runs[key+'_both']).all()
    base,adaptive=[runs[runs.policy.eq(p)].sort_values('run_id').reset_index(drop=True) for p in RULES]
    for name in ['run_id','block','kind','model','snr','band','count','location','sigma','noise_rms','signal_rms','f_star']:
        assert base[name].equals(adaptive[name])
    assert adaptive.paired_shared.between(81,np.minimum(base.measured,adaptive.measured)).all()
    assert base.base_pct.isna().all() and base.validation_n.eq(0).all() and base.calibration_n.eq(0).all()
    assert adaptive.base_pct.eq(adaptive.kind.map({'real':.75,'complex':.30})).all()
    assert np.allclose(adaptive.tolerance_pct,np.minimum(1.,np.hypot(adaptive.base_pct,adaptive.noise_est_pct)),atol=1e-12,rtol=0.)
    assert adaptive.calibration_n.eq(112).all()
    valid=adaptive.converged.eq(1)
    assert adaptive.final_validation_pct.le(adaptive.tolerance_pct).eq(valid).all()
    return [base,adaptive]


def reconciliation(scans,prior,cohort):
    records=[]
    for rule,data,old in zip(RULES,scans,prior,strict=True):
        assert len(data)==len(old)==N and data.run_id.equals(old.run_id)
        for kind in ['real','complex']:
            part=data.kind.eq(kind)
            df=data[part]
            prev=old[part]
            same=lambda name: int(df[name].eq(prev[name]).sum())
            errors=['est5_E_pct','est10_E_pct','ref5_E_pct','ref10_E_pct']
            nrmse=np.abs(df[errors]-prev[errors]).to_numpy()
            assert np.isfinite(nrmse).all()
            records.append(dict(cohort=cohort,policy=rule,kind=kind,n=len(df),
                                compared_to='baseline' if rule=='baseline' else ('adaptive_075' if kind=='real' else 'adaptive_030'),
                                same_points=same('measured'),same_route=same('route_sha256'),
                                same_readings=same('readings_sha256'),same_stop=same('stop'),same_stage=same('stage'),
                                same_f_hat=same('f_hat'),same_joint5=same('est5_joint'),same_joint10=same('est10_joint'),
                                max_abs_E_difference_pp=float(nrmse.max())))
    return records


def intervals(scans,cohort):
    df=scans[0]
    units=df[['block','band','count','sigma']].drop_duplicates().reset_index(drop=True)
    assert len(units)==165 and units.block.nunique()==165
    ids=pd.Index(units.block).get_indexer(df.block)
    r=np.random.default_rng(SEED)
    weights=np.zeros((DRAWS,len(units)))
    for _,sub in units.groupby(['band','count','sigma']):
        n=len(sub)
        weights[:,sub.index]=r.multinomial(n,np.full(n,1./n),size=DRAWS)
    def totals(x):
        values=np.bincount(ids,weights=np.asarray(x,dtype=float))
        return np.r_[values.sum(),weights@values]
    records=[]
    for group in ['all','real','complex']:
        mask=df.kind.eq(group) if group!='all' else np.ones(N,bool)
        n=mask.sum()
        assert (totals(mask)==n).all()
        def estimates(x):
            normal=x.converged.eq(1)&mask
            result={'mean_points':totals(mask*x.measured)/n,'normal_pct':100*totals(normal)/n}
            for k in ['5','10']:
                e=x['est'+k+'_E_pct']
                j=x['est'+k+'_joint'].eq(1)
                result['joint'+k+'_pct']=100*totals(j&mask)/n
                result['normal_joint'+k+'_pct']=100*totals(j&normal)/n
                denom=totals(normal)
                result['false_exit'+k+'_pct']=np.divide(100*totals(normal&e.gt(1.)),denom,
                                                        out=np.full_like(denom,np.nan),where=denom>0)
                result['ref_joint'+k+'_pct']=100*totals(mask*x['ref'+k+'_joint'])/n
            result['joint_both_pct']=100*totals(mask*x.est_both)/n
            return result
        base,adaptive=map(estimates,scans)
        delta={k:adaptive[k]-base[k] for k in base}
        delta['points_relative_pct']=100*(adaptive['mean_points']/base['mean_points']-1.)
        for policy,values in [('baseline',base),('adaptive',adaptive),('adaptive_minus_baseline',delta)]:
            for metric,x in values.items():
                samples=x[1:][np.isfinite(x[1:])]
                valid=len(samples)
                identical=valid<2 or np.ptp(samples)==0
                lo,hi=(None,None) if identical else np.percentile(samples,[2.5,97.5])
                records.append(dict(cohort=cohort,group=group,policy=policy,metric=metric,estimate=x[0],
                                    lower95=lo,upper95=hi,valid_draws=valid,constant_resamples=int(identical)))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--cohort',choices=COHORTS)
    parser.add_argument('--export-controls',type=Path,
                        help='Build a .csv.gz comparison archive from the original fixed-tolerance runs and exit')
    args=parser.parse_args()
    if not __debug__:
        parser.error('Enable assertions for verification.')
    repo,out=args.repo.resolve(),args.out.resolve()
    if args.export_controls:
        if args.export_controls.exists() or not args.export_controls.name.endswith('.csv.gz'):
            parser.error('Choose a new .csv.gz file for the comparison archive.')
        export_controls(repo,args.export_controls)
        return
    sys.path.insert(0,str(repo/'results_independent_validation'))
    import summarize as historical_stats
    assert hashlib.sha256(Path(historical_stats.__file__).read_bytes()).hexdigest()=='fe1ced5be1ba3d3ed76c5a78e3831f2aa43471fb5536e660b1fe07671e31d243'
    aggregate,match,confidence,missed,stops,transitions=[],[],[],[],[],[]
    for cohort in (args.cohort,) if args.cohort else COHORTS:
        scans=verify(out,cohort)
        match.extend(reconciliation(scans,controls(repo,cohort),cohort))
        confidence.extend(intervals(scans,cohort))
        def outcomes(df):
            return dict(normal=df.converged.eq(1),**historical_stats.indicators(df,'est'))
        a,b=map(outcomes,scans)
        for metric in a:
            transitions.append(dict(cohort=cohort,metric=metric,both=int((a[metric]&b[metric]).sum()),
                                    baseline_only=int((a[metric]&~b[metric]).sum()),
                                    adaptive_only=int((~a[metric]&b[metric]).sum()),
                                    neither=int((~a[metric]&~b[metric]).sum())))
        for label,d in zip(RULES,scans,strict=True):
            for name,sub in historical_stats.groups(d):
                for grid in ('est','ref'):
                    metrics=historical_stats.describe(label,name,sub,grid)
                    aggregate.append(dict(cohort=cohort,**metrics))
            good=d.converged.eq(1)
            missed.append(d[good&(d.est5_E_pct.gt(1)|d.est10_E_pct.gt(1))])
            for (snr,why),sub in d.groupby(['snr','stop']):
                stops.append(dict(cohort=cohort,policy=label,snr=snr,stop=why,n=len(sub),
                                  normal_n=int(sub.converged.sum()),mean_points=sub.measured.mean(),
                                  joint5_n=int(sub.est5_joint.sum()),joint10_n=int(sub.est10_joint.sum())))
    details=pd.DataFrame(aggregate)
    table=details[details.group.eq('all')&details.grid.eq('est')]
    print(table[['cohort','policy','total_points','mean_points','median_points','normal_n','false_exit10_n',
                 'A5_median_pct','A10_median_pct','joint5_n','joint10_n','joint_both_n','normal_joint10_n']].to_string(index=False))
    print(pd.DataFrame(match).to_string(index=False))
    if args.cohort:
        return
    save(table,out/'summary.csv')
    save(details,out/'by_condition.csv')
    save(match,out/'reconciliation.csv')
    save(confidence,out/'intervals.csv')
    save(pd.concat(missed),out/'false_exits.csv')
    save(stops,out/'stop_reasons.csv')
    save(transitions,out/'paired_outcomes.csv')


if __name__=='__main__':
    main()
