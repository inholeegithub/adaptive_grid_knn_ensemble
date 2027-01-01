"""Aggregate complete independent scans. Weighted intervals resample layout blocks, preserving matches."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

LABELS = ("baseline", "adaptive_030", "adaptive_075")
PAIRS = ((0,1),(0,2),(1,2))
GOOD = ("stable","confirmed","noise confirmed")
N = 4800
DRAWS = 10000
BOOT_SEED = 614807


def read(path):
    return pd.read_csv(path, float_precision='round_trip', low_memory=False, encoding='utf-8-sig')


def save(rows, path):
    pd.DataFrame(rows).to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g')


def load_data(folder):
    data=read(folder/'raw/scans.csv')
    stages=read(folder/'raw/stages.csv')
    matched=read(folder/'raw/shared.csv')
    names=['policy','run_id']
    assert len(data)==3*N and not data.duplicated(names).any()
    assert set(data.policy)==set(LABELS) and data.field_id.nunique()==300
    assert data.groupby(['policy','field_id','snr','kind','model']).size().eq(1).all()
    assert data.groupby(['policy','snr','kind','model']).size().eq(300).all()
    assert len(matched)==3*N and matched.shared_points.ge(81).all() and matched.equal.eq(1).all()
    assert not matched.duplicated(['run_id','first','second']).any()
    assert set(matched.run_id)==set(data.run_id) and matched.groupby('run_id').size().eq(3).all()
    assert data.same_shared_values.eq(1).all() and data.callback_reads.eq(data.measured).all()
    assert data.converged.eq(data.stop.isin(GOOD)).all()
    assert not stages.duplicated(names+['stage']).any()
    stages.sort_values(names+['stage'],inplace=True)
    per=stages.groupby(names)
    assert per.new.cumsum().eq(stages.cumulative).all()
    assert (per.cumcount()+1).eq(stages.stage).all()
    last=stages.drop_duplicates(names,keep='last').set_index(names).sort_index()
    ordered=data.set_index(names).sort_index()
    assert ordered.index.equals(last.index)
    for key, col in [('stage','stage'),('cumulative','measured'),('frequency','f_hat')]:
        assert last[key].eq(ordered[col]).all()
    for col in ['validation_n','calibration_n']:
        assert per[col].sum().eq(ordered[col]).all()
    assert ordered.stage.between(2,7).all()
    assert ordered.loc[ordered.converged.eq(1),'change_pct'].le(2.0+1e-12).all()
    fresh=stages[stages.validation_n.gt(0)]
    assert fresh.validation_n.between(24,168).all()
    assert fresh.change_pct.le(2.+1.e-12).all() and fresh.cumulative.le(fresh.budget).all()
    assert (fresh.validation_pct<=fresh.tolerance_pct).eq(fresh.validation_pass).all()
    assert (stages[stages.validation_pass.eq(True)].set_index(names).index.sort_values().equals(
        ordered.loc[ordered.converged.eq(1)&ordered.rule.eq('adaptive')].index))
    for col, f in [('est','f_hat'),('ref','f_star')]:
        for k in [5,10]:
            prefix=col+str(k)+'_'
            side=1+np.ceil(2*k*data[f])
            points=side**2
            assert side.eq(data[prefix+'side']).all() and points.eq(data[prefix+'N']).all()
            assert np.allclose(data[prefix+'A_pct'],100*(points-data.measured)/points,rtol=0,atol=1.e-10)
            err=data[prefix+'E_pct']
            assert err.ge(0).all() and np.isfinite(err).all()
            assert ((2*data.measured<=points)&(err<=1)).eq(data[prefix+'joint']).all()
        assert (data[col+'5_joint']*data[col+'10_joint']).eq(data[col+'_both']).all()
    scans=[data[data.policy==key].sort_values('run_id').reset_index(drop=True) for key in LABELS]
    for i,df in enumerate(scans):
        assert len(df)==N
        for key in ['run_id','block','field_id','snr','kind','model','signal_rms','noise_rms','f_star','ref5_N','ref10_N']:
            assert df[key].equals(scans[0][key])
        if i==0:
            assert df.rule.eq('baseline').all() and df.validation_n.eq(0).all() and df.calibration_n.eq(0).all()
        else:
            assert df.rule.eq('adaptive').all() and df.base_pct.eq((0,.30,.75)[i]).all()
            assert np.allclose(df.tolerance_pct,np.minimum(1.,np.hypot(df.base_pct,df.noise_est_pct)),rtol=0,atol=1e-12)
            assert df.noise_est_pct.equals(scans[1].noise_est_pct)
            assert df.calibration_n.gt(0).all()
            assert df.loc[df.converged.eq(1),'final_validation_pct'].notna().all()
    return scans


def indicators(d, grid):
    normal=d.converged.eq(1)
    a,b=grid+'5_',grid+'10_'
    answer={}
    for k,prefix in (('5',a),('10',b)):
        at_least=d[prefix+'A_pct']>=50
        accurate=d[prefix+'E_pct']<=1
        joint=at_least&accurate
        answer['A'+k+'_pass']=at_least
        answer['E'+k+'_pass']=accurate
        answer['joint'+k]=joint
        answer['false_exit'+k]=normal&~accurate
        answer['normal_joint'+k]=normal&joint
    answer['joint_both']=answer['joint5']&answer['joint10']
    answer['normal_joint_both']=answer['joint_both']&normal
    answer['false_exit_either']=answer['false_exit5']|answer['false_exit10']
    return answer


def describe(name, group, d, grid):
    exits=int(d.converged.sum())
    r=dict(policy=name,group=group,grid=grid,n=len(d),
           total_points=int(d.measured.sum()),mean_points=d.measured.mean(),median_points=d.measured.median(),
           mean_calibration=d.calibration_n.mean(),mean_validation=d.validation_n.mean(),
           median_tolerance_pct=d.tolerance_pct.median(),normal_n=exits,normal_pct=100*exits/len(d))
    for k in ['5','10']:
        for metric in ('A','E'):
            x=d[grid+k+'_'+metric+'_pct']
            r[metric+k+'_median_pct']=x.median()
            r[metric+k+'_mean_pct']=x.mean()
    for col,flag in indicators(d,grid).items():
        denom=exits if col.startswith('false_exit') else len(d)
        r[col+'_n']=int(flag.sum())
        r[col+'_pct']=100*flag.sum()/denom if denom else np.nan
    return r


def groups(d):
    yield "all",d
    for var in ("kind","model","snr","location","count","sigma","band"):
        for val,sub in d.groupby(var):
            yield f"{var}={val}", sub
    for key,sub in d.groupby(['sigma','location']):
        yield f'sigma={key[0]} / location={key[1]}',sub
    for cols in [('kind','model'),('kind','model','snr')]:
        for key,sub in d.groupby(list(cols)):
            yield ' / '.join(key),sub


def paired(scans):
    frame=scans[0]
    units=frame[['block','band','count','sigma']].drop_duplicates().reset_index(drop=True)
    assert len(units)==165 and not units.block.duplicated().any()
    which=pd.Index(units.block).get_indexer(frame.block)
    rng=np.random.default_rng(BOOT_SEED)
    weights=np.zeros((DRAWS,len(units)),float)
    for _,sub in units.groupby(['band','count','sigma']):
        size=len(sub)
        weights[:,sub.index]=rng.multinomial(size,np.ones(size)/size,DRAWS)
    assert (weights@np.bincount(which)==N).all()
    def sums(x):
        v=np.asarray(x,dtype=float)
        return float(v.sum()),weights@np.bincount(which,weights=v)
    def average(x):
        total,samples=sums(x)
        return total/N,samples/N
    def median(x):
        vals=np.asarray(x)
        order=np.argsort(vals)
        block=which[order]
        sorted_vals=vals[order]
        medians=[]
        for s in range(0,DRAWS,200):
            cumulative=np.cumsum(weights[s:s+200,block],axis=1,dtype=np.int32)
            first=np.argmax(cumulative>=N//2,axis=1)
            second=np.argmax(cumulative>N//2,axis=1)
            medians.append((sorted_vals[first]+sorted_vals[second])/2.)
        return float(np.median(vals)),np.concatenate(medians)
    def measures(d):
        n,counts=sums(d.converged)
        statistics={'mean_points':average(d.measured),'median_points':median(d.measured),
                    'normal_pct':average(d.converged*100)}
        for k in ('5','10'):
            statistics['A'+k+'_median_pct']=median(d['est'+k+'_A_pct'])
            statistics['A'+k+'_mean_pct']=average(d['est'+k+'_A_pct'])
        for col,flag in indicators(d,'est').items():
            if col.startswith('false_exit'):
                numer,reps=sums(flag)
                statistics[col+'_pct']=(100*numer/n,np.divide(100*reps,counts,out=np.full_like(reps,np.nan),where=counts>0))
            else:
                statistics[col+'_pct']=average(100*flag)
        for k in ('5','10'):
            statistics['ref_joint'+k+'_pct']=average(100*d['ref'+k+'_joint'])
        for kind in ('real','complex'):
            group=d.kind.eq(kind)
            assert (weights@np.bincount(which,weights=group.astype(int))==N//2).all()
            statistics[kind+'_mean_points']=average(2*d.measured*group)
            statistics[kind+'_normal_pct']=average(200*d.converged*group)
            for k in ('5','10'):
                statistics[kind+'_joint'+k+'_pct']=average(200*d['est'+k+'_joint']*group)
        return statistics
    all_stats=[measures(d) for d in scans]
    rows=[]
    def put(first,second,metric,point,sample):
        low,high=np.nanpercentile(sample,[2.5,97.5])
        constant=np.nanmax(sample)==np.nanmin(sample)
        if constant:
            low=high=np.nan
        rows.append(dict(reference=first,policy=second,metric=metric,estimate=point,lower95=low,upper95=high,
                         valid_draws=int(np.isfinite(sample).sum()),constant_resamples=int(constant)))
    for name,metrics in zip(LABELS,all_stats):
        for metric,(point,sample) in metrics.items():
            put("absolute",name,metric,point,sample)
    for i,j in PAIRS:
        for metric,(point,sample) in all_stats[j].items():
            base,rep=all_stats[i][metric]
            put(LABELS[i],LABELS[j],metric,point-base,sample-rep)
        for prefix in ('','real_','complex_'):
            a,ra=all_stats[i][prefix+'mean_points']
            b,rb=all_stats[j][prefix+'mean_points']
            put(LABELS[i],LABELS[j],prefix+'point_change_relative_pct',100*(b/a-1),100*(rb/ra-1))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    out=args.out
    if not __debug__:
        p.error("Enable assertions during analysis.")
    scans=load_data(out)
    summary=pd.DataFrame([describe(label,group,sub,grid) for label,d in zip(LABELS,scans)
                          for group,sub in groups(d) for grid in ('est','ref')])
    save(summary,out/'by_condition.csv')
    table=summary[summary.group.eq('all')&summary.grid.eq('est')]
    save(table,out/'summary.csv')
    transitions=[]
    for i,j in PAIRS:
        def flags(d):
            m=indicators(d,'est')
            return dict(normal=d.converged.eq(1),**m)
        a,b=flags(scans[i]),flags(scans[j])
        for k in a:
            transitions.append(dict(first=LABELS[i],second=LABELS[j],event=k,
                    both=(a[k]&b[k]).sum(),first_only=(a[k]&~b[k]).sum(),
                    second_only=(~a[k]&b[k]).sum(),neither=(~a[k]&~b[k]).sum()))
    save(transitions,out/'paired_transitions.csv')
    reasons=[]
    for name,d in zip(LABELS,scans):
        for (level,stop),g in d.groupby(['snr','stop']):
            reasons.append(dict(policy=name,snr=level,reason=stop,scans=len(g),mean_points=g.measured.mean(),
                                joint5_n=g.est5_joint.sum(),joint10_n=g.est10_joint.sum(),
                                normal_n=g.converged.sum(),false_exit10_n=(g.converged.eq(1)&g.est10_E_pct.gt(1)).sum()))
    save(reasons,out/'stop_reasons.csv')
    flagged=pd.concat([d[d.converged.eq(1)&(d.est5_E_pct.gt(1)|d.est10_E_pct.gt(1))] for d in scans])
    save(flagged[['policy','run_id','snr','kind','model','method','stage','measured','stop','pred_pct',
                  'tolerance_pct','final_validation_pct','est5_A_pct','est5_E_pct','est10_A_pct','est10_E_pct',
                  'ref5_E_pct','ref10_E_pct']],out/'false_exits.csv')
    print(table[['policy','mean_points','median_points','normal_n','false_exit10_n','A5_median_pct',
                 'A10_median_pct','joint5_n','joint10_n','joint_both_n','normal_joint10_n']].to_string(index=False),flush=True)
    save(paired(scans),out/'intervals.csv')


if __name__=='__main__':
    main()
