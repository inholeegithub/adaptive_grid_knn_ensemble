"""Reconcile the requested metrics on matched scans at k=5 and k=10."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GROUPS = ("discovery","holdout","new")
CONVERGED = ("stable","confirmed","noise confirmed")
KEYS = ("kind","snr","model")
LABELS = ["cohort","policy","kind","snr","model"]


def read(file):
    return pd.read_csv(file,encoding="utf-8-sig",float_precision="round_trip",dtype={"snr":str})


def save(d, target):
    pd.DataFrame(d).to_csv(target, index=False, float_format="%.12g",encoding="utf-8-sig")


def labels(data):
    yield "all_14400",data
    yield "combined_9600",data[data.cohort!="new"]
    for group in GROUPS:
        yield group,data[data.cohort==group]


def metrics(d):
    n=len(d)
    good=d.converged.eq(1)
    approved=good.sum()
    row=dict(n=n,stage_mean=d.stage.mean(),stage_median=d.stage.median(),
             points_total=d.measured.sum(),points_mean=d.measured.mean(),points_median=d.measured.median(),
             validation_mean=d.validation_n.mean(),normal_n=approved,normal_pct=100*approved/n,
             early_n=(good&(d.stage<7)).sum(),early_pct=100*(good&(d.stage<7)).mean(),
             normal_stage_mean=d.loc[good,"stage"].mean())
    for stage in range(1,8):
        row[f"stage{stage}_n"]=d.stage.eq(stage).sum()
        row[f"normal_stage{stage}_n"]=(good&d.stage.eq(stage)).sum()
    for k in (5,10):
        a,e=d[f"A{k}"],d[f"E{k}"]
        fail=good&e.gt(1.)
        joint=d[f"J{k}"]
        row.update({f"mean_A{k}_pct":a.mean(),f"median_A{k}_pct":a.median(),
                    f"median_E{k}_pct":e.median(),f"accuracy{k}_pct":100*e.le(1.).mean(),
                    f"false{k}_n":fail.sum(),f"false{k}_pct":100*fail.sum()/approved if approved else None,
                    f"joint{k}_n":joint.sum(),f"joint{k}_pct":100*joint.mean(),
                    f"normal_joint{k}_n":(good&joint).sum(),f"normal_joint{k}_pct":100*(good&joint).mean()})
    row["joint_both_pct"]=100*(d.J5&d.J10).mean()
    return row


def compare(d):
    a,b=(d.loc[d.policy.eq(policy)].sort_values("run_id").set_index("run_id") for policy in ("adaptive","adaptive_spatial"))
    assert a.index.equals(b.index)
    assert (a[["cohort","field_id","snr","kind","model","block"]]==b[["cohort","field_id","snr","kind","model","block"]]).all().all()
    assert np.allclose(a.noise_est_pct,b.noise_est_pct,atol=1.e-10,rtol=1.e-10)
    same=a.route_sha256.eq(b.route_sha256)
    assert a.readings_sha256[same].eq(b.readings_sha256[same]).all()
    result=dict(n=len(a),same_path_n=same.sum(),earlier_n=b.stage.lt(a.stage).sum(),later_n=b.stage.gt(a.stage).sum(),
                same_stage_n=b.stage.eq(a.stage).sum(),mean_points_delta=(b.measured-a.measured).mean(),
                fewer_points_n=b.measured.lt(a.measured).sum(),more_points_n=b.measured.gt(a.measured).sum(),
                gained_n=(b.converged>a.converged).sum(),lost_n=(b.converged<a.converged).sum())
    for k in (5,10):
        fa=a.converged.eq(1)&a[f"E{k}"].gt(1)
        fb=b.converged.eq(1)&b[f"E{k}"].gt(1)
        result.update({f"new_false{k}":(fb&~fa).sum(),f"prevented_false{k}":(fa&~fb).sum(),
                       f"gained_joint{k}":(b[f"J{k}"]&~a[f"J{k}"]).sum(),
                       f"lost_joint{k}":(a[f"J{k}"]&~b[f"J{k}"]).sum()})
    return result


def intervals(group, data):
    # Resample matched scene blocks within each design stratum. The same draws apply to both rules.
    old,new=(data[data.policy.eq(rule)].sort_values("run_id").reset_index(drop=True)
             for rule in ("adaptive","adaptive_spatial"))
    assert old.run_id.equals(new.run_id)
    units=old.drop_duplicates(["cohort","block"]).reset_index(drop=True)
    ids=pd.MultiIndex.from_frame(units[["cohort","block"]]).get_indexer(pd.MultiIndex.from_frame(old[["cohort","block"]]))
    rng=np.random.default_rng(64701)
    weights=np.zeros((10000,len(units)))
    for _,u in units.groupby(["cohort","band","count","sigma"]):
        m=len(u)
        weights[:,u.index]=rng.multinomial(m,np.full(m,1./m),len(weights))
    def total(s):
        t=np.bincount(ids,weights=np.asarray(s,float),minlength=len(units))
        return np.r_[t.sum(),weights@t]
    def values(d):
        good=d.converged.eq(1)
        n=total(np.ones(len(d)))
        denom=total(good)
        r=dict(points_mean=total(d.measured)/n,stage_mean=total(d.stage)/n,normal_pct=100*denom/n,
               early_pct=100*total(good&(d.stage<7))/n)
        for k in (5,10):
            r[f"mean_A{k}_pct"]=total(d[f"A{k}"])/n
            r[f"joint{k}_pct"]=100*total(d[f"J{k}"])/n
            r[f"normal_joint{k}_pct"]=100*total(good&d[f"J{k}"])/n
            r[f"false{k}_pct"]=100*total(good&d[f"E{k}"].gt(1))/denom
        return r
    a,b=values(old),values(new)
    for key in a:
        x=b[key]-a[key]
        low,high=np.percentile(x[1:],[2.5,97.5])
        yield dict(cohort=group,metric=key,delta=x[0],lower95=low,upper95=high,blocks=len(units))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--reference",type=Path,help="Optional directory of freshly replayed adaptive controls")
    args=parser.parse_args()
    out=args.out.resolve()
    raw=out/"raw"
    a=(read(HERE/"reference.csv.gz") if args.reference is None else
       pd.concat([read(args.reference/f"{g}.csv") for g in GROUPS],ignore_index=True))
    b=pd.concat([read(raw/f"{g}.csv") for g in GROUPS],ignore_index=True)
    log=pd.concat([read(raw/f"{g}_stages.csv") for g in GROUPS],ignore_index=True)
    assert len(a)==len(b)==14400 and a.run_id.is_unique and b.run_id.is_unique
    assert a.policy.eq("adaptive").all() and b.policy.eq("adaptive_spatial").all()
    assert len(log)==b.stage.sum() and not log.duplicated(["run_id","stage"]).any()
    assert log.groupby("run_id").new.cumsum().eq(log.cumulative).all()
    assert log.groupby("run_id").validation_n.sum().equals(b.set_index("run_id").validation_n.sort_index())
    assert (log.loc[log.stage.ge(5)&log.validation_n.gt(0),"test"]=="regional").all()
    assert not log[log.validation_n.eq(0)].accepted.eq(True).any()
    log=log.merge(b[["run_id","snr","kind","model","est10_E_pct","est5_E_pct"]],on="run_id",validate="many_to_one")
    q=log[log.test.eq("regional")].copy()
    q["measured"]=q.validation_n.eq(256)
    q["passes"]=q.accepted.eq(True)
    q["corrected"]=q.noise_rms_used.gt(0)&q.measured
    q["global_ok"]=q.validation_pct.le(q.limit_pct)
    q["region_veto"]=q.global_ok&q.worst_pct.gt(1.4)
    q["wrong10"]=q.passes&q.est10_E_pct.gt(1.)
    assert q.passes.eq(q.global_ok&q.worst_pct.le(1.4)).all()
    assert q[q.measured].corrected.eq(q[q.measured].snr.eq("40")).all()
    assert q.loc[q.measured,"cumulative"].le(q.loc[q.measured,"budget"]).all()
    q["raw_over_limit"]=q.raw_pct.gt(q.limit_pct)&q.passes
    save(q.groupby(["cohort","kind","snr","stage","method"],as_index=False)[
        ["measured","corrected","global_ok","region_veto","passes","raw_over_limit","wrong10"]].sum(),out/"regional_checks.csv")
    d=pd.concat([a,b],ignore_index=True)
    assert d.measured.eq(d.callback_reads).all() and d.converged.eq(d.stop.isin(CONVERGED)).all()
    assert d.groupby(["cohort","kind","snr","model","policy"]).size().eq(300).all()
    for k in (5,10):
        e=d[f"est{k}_E_pct"]
        assert np.isfinite(e).all() and e.ge(0).all()
        d[f"E{k}"]=e
        d[f"A{k}"]=100*(1-d.measured/d[f"est{k}_N"])
        d[f"J{k}"]=e.le(1.)&d[f"A{k}"].ge(50.)
        assert np.allclose(b[f"est{k}_A_pct"],d.loc[d.policy.eq("adaptive_spatial"),f"A{k}"])
    summary,detail,paired,bounds=[],[],[],[]
    for group,subset in labels(d):
        if group in ("all_14400","combined_9600","new"):
            bounds.extend(intervals(group,subset))
        for keys in [[],["kind"],["snr"],["model"],["kind","snr"],["kind","snr","model"]]:
            for key,split in (subset.groupby(keys) if keys else [((),subset)]):
                if not isinstance(key,tuple):
                    key=(key,)
                info=dict(cohort=group,kind="all",snr="all",model="all")
                info.update(dict(zip(keys,key,strict=True)))
                paired.append(dict(**info,**compare(split)))
                for policy,x in split.groupby("policy"):
                    rec=dict(**info,policy=policy,**metrics(x))
                    (detail if keys else summary).append(rec)
    # An exploratory rule can choose between the paired trajectories after their identical
    # Stage 2 calibration. This estimate never uses the scene label or the reference error.
    assert a.set_index("run_id").noise_est_pct.sort_index().sub(
        b.set_index("run_id").noise_est_pct.sort_index()).abs().max() < 1.e-9
    select = d.noise_est_pct.le(.5).eq(d.policy.eq("adaptive_spatial"))
    switched = d.loc[select].copy()
    assert len(switched)==len(a) and switched.run_id.is_unique
    save([dict(cohort=group,policy="exploratory_low_noise_only",**metrics(subset))
          for group,subset in labels(switched)],out/"exploratory_switch.csv")
    save(summary,out/"summary.csv")
    save(detail,out/"by_condition.csv")
    save(paired,out/"paired_changes.csv")
    save(bounds,out/"paired_intervals.csv")
    save(d.groupby(["cohort","policy","kind","snr","stage","stop","converged"]).size().reset_index(name="n"),out/"stops.csv")
    save(d.loc[d.converged.eq(1)&(d.E5.gt(1)|d.E10.gt(1)),
               ["cohort","run_id","policy","method","stage","measured","snr","count","sigma","A5","A10","E5","E10"]],out/"false_exits.csv")
    pairs=d.pivot(index="run_id",columns="policy",values=["stage","stop","measured","validation_n","converged","A5","A10","E5","E10","J5","J10"])
    pairs.columns=["_".join(col) for col in pairs.columns]
    save(a[["run_id","cohort","field_id","kind","model","snr"]].merge(pairs.reset_index(),on="run_id",validate="one_to_one"),out/"pairs.csv")
    print(pd.DataFrame(summary)[["cohort","policy","stage_mean","points_mean","normal_n","normal_pct","false10_n",
          "false10_pct","mean_A5_pct","mean_A10_pct","joint5_pct","joint10_pct"]].round(4).to_string(index=False))
    print("Regional checks by stage")
    print(q.groupby("stage")[["measured","corrected","passes","region_veto","wrong10"]].sum())
    print("Noise estimate range in percent")
    print(b.groupby("snr").noise_est_pct.agg(["min","max"]))
    print("Noise correction applied to",q[q.corrected].run_id.nunique(),"scans")
    print("Incomplete coverage or budget",len(q)-q.measured.sum())


if __name__=="__main__":
    main()
