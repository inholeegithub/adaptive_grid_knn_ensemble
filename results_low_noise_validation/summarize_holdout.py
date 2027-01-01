"""Analyze matched scans without using reference error or nominal SNR to select the policy."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RULES = ("adaptive","adaptive_spatial","low_noise_only")
CONTRASTS = ((RULES[2],RULES[0]),(RULES[2],RULES[1]),(RULES[1],RULES[0]))
ALL = "all"


def read(path):
    return pd.read_csv(path,encoding="utf-8-sig",float_precision="round_trip",dtype={"snr":str})


def save(path,rows):
    pd.DataFrame(rows).to_csv(path,encoding="utf-8-sig",index=False,float_format="%.12g")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(out,proto,data,history):
    assert proto["cutoff_fraction"]==.005 and tuple(proto["policy_order"])==RULES
    assert sha(HERE/"run_holdout.py")==proto["launcher_sha256"]
    assert sha(out/"raw"/"fields.json")==proto["test_fields_sha256"]
    assert data.shape[0]==18000 and data.field_id.nunique()==300 and data.block.nunique()==165
    assert not data.duplicated(["run_id","policy"]).any()
    assert data.groupby(["policy","kind","snr","model"]).size().eq(300).all()
    assert data.groupby("run_id").size().eq(3).all()
    assert data.groupby("run_id").initial_sha256.nunique().eq(1).all()
    assert data.groupby("run_id").noise_est_pct.nunique().eq(1).all()
    assert data.noise_est_pct.ge(0).all() and data.calibration_n.eq(112).all()
    assert data.callback_reads.eq(data.measured).all()
    assert data.converged.eq(data.stop.isin(proto["metrics"]["normal_stops"])).all()
    assert data.snr.eq(proto["extra_snr"]).equals(data.group.eq("boundary"))
    assert set(data[data.group=="main"].snr)==set(proto["primary_levels"])
    assert np.allclose(data.noise_rms[data.group=="boundary"]/data.signal_rms[data.group=="boundary"],.005,rtol=0,atol=1.e-14)
    for k in (5,10):
        intervals=2*k*data.f_hat.to_numpy()
        near=np.rint(intervals)
        rounded=np.where((near>0)&(np.abs(near-intervals)<=4*np.spacing(intervals)),near,intervals)
        N=(np.ceil(rounded)+1)**2
        assert (data[f"N{k}"]==N).all()
        assert np.allclose(data[f"A{k}"],100*(1-data.measured/N),rtol=0,atol=1.e-10)
        assert np.isfinite(data[f"E{k}"]).all() and data[f"E{k}"].ge(0).all()
        assert data[f"J{k}"].eq(data[f"A{k}"].ge(50)&data[f"E{k}"].le(1)).all()
    keys=["run_id","policy"]
    assert history.shape[0]==data.stage.sum() and not history.duplicated(keys+["stage"]).any()
    groups=history.groupby(keys)
    assert (groups.cumcount()+1).eq(history.stage).all() and history.stage.between(1,7).all()
    assert groups.new.cumsum().eq(history.cumulative).all()
    last=history.drop_duplicates(keys,keep="last").set_index(keys).sort_index()
    scans=data.set_index(keys).sort_index()
    assert last.index.equals(scans.index)
    assert last.stage.eq(scans.stage).all() and last.cumulative.eq(scans.measured).all()
    assert last.accepted.eq(True).eq(scans.converged).all()
    assert groups.validation_n.sum().eq(scans.validation_n).all()
    assert (history.loc[history.accepted.eq(True),"change_pct"]<=2.0000000001).all()
    valid=history[history.validation_n.gt(0)]
    assert valid.cumulative.le(valid.budget).all()
    assert valid.test.eq("regional").eq(valid.validation_n.eq(256)).all()
    assert valid.accepted.eq(True).eq(valid.tested_pct.le(valid.limit_pct)&
            (valid.test.ne("regional")|valid.worst_pct.le(1.4))).all()
    switched=data[data.policy=="low_noise_only"].set_index("run_id").sort_index()
    assert switched.selected.eq(np.where(switched.noise_est_pct<=.5,"adaptive_spatial","adaptive")).all()
    parents=data[data.policy!="low_noise_only"]
    assert parents.policy.eq(parents.selected).all()
    paired=parents.set_index(keys).loc[pd.MultiIndex.from_arrays([switched.index,switched.selected])].reset_index().set_index("run_id")
    for key in ("stage","stop","measured","method","validation_n","route_sha256","readings_sha256","N5","N10","J5","J10"):
        assert switched[key].eq(paired[key]).all(), key
    deltas=(switched[["E5","E10"]]-paired[["E5","E10"]]).abs().max().to_dict()
    assert max(deltas.values())<1.e-7
    return dict(verified_scans=len(data),verified_stages=len(history),matched_triplets=len(switched),
                same_stage2_paths_and_readings=len(switched),matched_selected_paths_and_readings=len(paired),
                max_error_difference_pct_points=deltas)


def metrics(d):
    normal=d.converged.eq(1)
    approved=int(normal.sum())
    early=normal & (d.stage<7)
    out=dict(n=len(d),stage_mean=d.stage.mean(),stage_median=d.stage.median(),points_total=d.measured.sum(),
             points_mean=d.measured.mean(),points_median=d.measured.median(),validation_mean=d.validation_n.mean(),
             normal_n=approved,normal_pct=100*normal.mean(),normal_stage_mean=d.loc[normal,"stage"].mean(),
             early_n=early.sum(),early_pct=100*early.mean(),regional_policy_n=d.selected.eq("adaptive_spatial").sum())
    for stage in range(1,8):
        out[f"stage{stage}_n"]=d.stage.eq(stage).sum()
        out[f"normal_stage{stage}_n"]=(normal&d.stage.eq(stage)).sum()
    for k in (5,10):
        A,E=d[f"A{k}"],d[f"E{k}"]
        wrong=normal & E.gt(1.)
        joint=d[f"J{k}"].eq(1)
        out.update({f"false{k}_n":wrong.sum(),f"false{k}_pct":100*wrong.sum()/approved if approved else None,
                    f"false{k}_all_pct":100*wrong.mean(),f"false{k}_blocks":d.loc[wrong,"block"].nunique(),
                    f"mean_A{k}_pct":A.mean(),f"median_A{k}_pct":A.median(),f"median_E{k}_pct":E.median(),
                    f"accurate{k}_pct":100*E.le(1.).mean(),f"joint{k}_n":joint.sum(),f"joint{k}_pct":100*joint.mean(),
                    f"normal_joint{k}_n":(normal&joint).sum(),f"normal_joint{k}_pct":100*(normal&joint).mean()})
    out["joint_both_pct"]=100*(d.J5.eq(1)&d.J10.eq(1)).mean()
    return out


def cells(d):
    for group,sample in d.groupby("group"):
        levels=[ALL,*["clean","50","40","30"]] if group=="main" else [ALL]
        for kind,snr,model in itertools.product([ALL,"real","complex"],levels,[ALL,"Multi-KNN","Multi-RBF"]):
            section=sample
            for col,key in (("kind",kind),("snr",snr),("model",model)):
                if key!=ALL:
                    section=section[section[col].eq(key)]
            assert len(section)>0
            yield dict(group=group,kind=kind,snr=snr,model=model),section


def paired_changes(x,y):
    assert x.index.equals(y.index)
    out=dict(n=len(x),same_path_n=x.route_sha256.eq(y.route_sha256).sum(),
             earlier_n=x.stage.lt(y.stage).sum(),later_n=x.stage.gt(y.stage).sum(),
             same_stage_n=x.stage.eq(y.stage).sum(),mean_points_delta=(x.measured-y.measured).mean(),
             fewer_points_n=x.measured.lt(y.measured).sum(),more_points_n=x.measured.gt(y.measured).sum(),
             gained_normal_n=x.converged.gt(y.converged).sum(),lost_normal_n=x.converged.lt(y.converged).sum())
    for k in (5,10):
        xf=x.converged.eq(1)&x[f"E{k}"].gt(1.)
        yf=y.converged.eq(1)&y[f"E{k}"].gt(1.)
        out.update({f"new_false{k}_n":(xf & ~yf).sum(),f"prevented_false{k}_n":(yf & ~xf).sum(),
                    f"gained_joint{k}_n":x[f"J{k}"].gt(y[f"J{k}"]).sum(),
                    f"lost_joint{k}_n":x[f"J{k}"].lt(y[f"J{k}"]).sum()})
    return out


def paired_intervals(d,settings):
    # Hold out entire blocks and resample those units in pairs to preserve shared scene randomness.
    units=d.drop_duplicates("block").sort_values("block").reset_index(drop=True)
    assert len(units)==165
    rng=np.random.default_rng(settings["seed"])
    w=np.zeros((settings["draws"],len(units)))
    for _,stratum in units.groupby(settings["strata"]):
        n=len(stratum)
        w[:,stratum.index]=rng.multinomial(n,np.full(n,1./n),len(w))
    def estimates(df):
        idx=pd.Index(units.block).get_indexer(df.block)
        assert np.min(idx)>=0
        def total(s):
            vals=np.bincount(idx,weights=np.asarray(s,float),minlength=len(units))
            return np.r_[vals.sum(),w@vals]
        n=total(np.ones(len(df)))
        norm=df.converged.eq(1)
        approved=total(norm)
        r=dict(normal_pct=100*approved/n,points_mean=total(df.measured)/n,
               stage_mean=total(df.stage)/n,early_pct=100*total(norm&df.stage.lt(7))/n)
        for k in (5,10):
            wrong=total(norm&df[f"E{k}"].gt(1))
            r[f"false{k}_pct"]=np.divide(100*wrong,approved,out=np.full_like(wrong,np.nan),where=approved>0)
            r[f"mean_A{k}_pct"]=total(df[f"A{k}"])/n
            r[f"joint{k}_pct"]=100*total(df[f"J{k}"])/n
            r[f"normal_joint{k}_pct"]=100*total(norm&df[f"J{k}"].eq(1))/n
        return r

    for group,section in d.groupby("group"):
        for kind in (ALL,"real","complex"):
            f=section if kind==ALL else section[section.kind.eq(kind)]
            samples={key:estimates(f[f.policy.eq(key)]) for key in RULES}
            for rule,ref in CONTRASTS:
                for metric,values in samples[rule].items():
                    diff=values-samples[ref][metric]
                    finite=diff[1:][np.isfinite(diff[1:])]
                    constant=len(finite)<2 or np.ptp(finite)<1.e-12
                    low,high=(None,None) if constant else np.percentile(finite,[2.5,97.5])
                    yield dict(group=group,kind=kind,policy=rule,reference=ref,metric=metric,delta=diff[0],
                               lower95=low,upper95=high,valid_draws=len(finite),constant=int(constant))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    out=parser.parse_args().out.resolve()
    raw=out/"raw"
    protocol=json.loads((raw/"protocol.json").read_text())
    d=read(raw/"scans.csv")
    history=read(raw/"stages.csv")
    checks=verify(out,protocol,d,history)
    (out/"audit.json").write_text(json.dumps(checks,indent=2)+"\n")
    summary,groups,changes=[],[],[]
    for labels,sample in cells(d):
        rows={key:sample[sample.policy==key].set_index("run_id").sort_index() for key in RULES}
        for key,part in rows.items():
            target=summary if labels["kind"]==labels["snr"]==labels["model"]==ALL else groups
            target.append(dict(**labels,policy=key,**metrics(part)))
        for key,ref in CONTRASTS:
            changes.append(dict(**labels,policy=key,reference=ref,**paired_changes(rows[key],rows[ref])))
    save(out/"summary.csv",summary)
    save(out/"by_condition.csv",groups)
    save(out/"paired_changes.csv",changes)
    save(out/"paired_intervals.csv",list(paired_intervals(d,protocol["bootstrapping"])))
    save(out/"stage_counts.csv",d.groupby(["group","policy","stage","stop","converged"]).size().reset_index(name="n"))
    save(out/"false_exits.csv",d[d.converged.eq(1)&(d.E5.gt(1.)|d.E10.gt(1.))][[
        "group","policy","run_id","selected","model","snr","kind","noise_est_pct","block","sigma","count","location",
        "method","stage","measured","A5","A10","E5","E10"]])
    chosen=d[d.policy.eq("low_noise_only")].copy()
    chosen["uses_spatial"]=chosen.selected.eq("adaptive_spatial")
    report=chosen.groupby(["group","snr","kind","model"]).agg(n=("selected","size"),
        spatial_n=("uses_spatial","sum"),spatial_fraction=("uses_spatial","mean"),
        min_r_pct=("noise_est_pct","min"),median_r_pct=("noise_est_pct","median"),max_r_pct=("noise_est_pct","max")).reset_index()
    save(out/"switch_counts.csv",report)
    sample=chosen[["run_id","field_id","group","kind","snr","model","block","noise_est_pct","selected"]]
    outcomes=d.pivot(index="run_id",columns="policy",values=["stage","stop","measured","validation_n","converged","A5","A10","E5","E10","J5","J10"])
    outcomes.columns=["_".join(x) for x in outcomes.columns]
    save(out/"matched.csv",sample.merge(outcomes.reset_index(),on="run_id",validate="one_to_one"))
    print(json.dumps(checks, indent=2))
    print(pd.DataFrame(summary)[["group","policy","stage_mean","points_mean","normal_n","normal_pct","false5_n",
        "false5_pct","false10_n","false10_pct","mean_A5_pct","mean_A10_pct","joint5_pct","joint10_pct"]].round(4).to_string(index=False))

if __name__=="__main__":
    main()
