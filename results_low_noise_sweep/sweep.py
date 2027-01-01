"""Score every selector using matched parent paths and the measured Stage 2 calibration only."""
import new_cohort as nc
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE,SPATIAL=nc.PARENTS
GOOD={"stable","confirmed","noise confirmed"}
GRID=nc.GRID
KINDS=("real","complex")
COLUMNS=("run_id field_id block kind band snr model count sigma location group policy "
         "initial_sha256 noise_est_pct stop stage method converged measured validation_n "
         "route_sha256 readings_sha256 callback_reads calibration_n f_hat N5 N10 E5 E10 A5 A10 J5 J10").split()


def read(path):
    return pd.read_csv(path,encoding="utf-8-sig",float_precision="round_trip",dtype={"snr":str})


def save(rows,path):
    pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8-sig",float_format="%.12g")


def paired(repo,out,cohort):
    path=repo/"results_low_noise_validation"/"raw"/"scans.csv" if cohort=="selection" else out/"raw"/"scans.csv"
    if cohort=="selection":
        assert nc.digest(path)==nc.OLD_SCANS
    src=read(path)
    n=6000 if cohort=="selection" else 7200
    assert len(src)==(3 if cohort=="selection" else 2)*n
    assert not src.duplicated(["policy","run_id"]).any()
    assert src.field_id.nunique()==300 and src.block.nunique()==165
    assert src.noise_est_pct.ge(0).all() and np.isfinite(src.noise_est_pct).all()
    assert src.callback_reads.eq(src.measured).all() and src.calibration_n.eq(112).all()
    assert src.stop.isin(GOOD).eq(src.converged).all()
    for k in (5,10):
        t=2*k*src.f_hat.to_numpy()
        r=np.rint(t)
        side=1+np.ceil(np.where((r>0)&(abs(r-t)<=4*np.spacing(t)),r,t))
        assert (src[f"N{k}"]==side**2).all()
        assert np.isfinite(src[f"E{k}"]).all()
        assert np.allclose(src[f"A{k}"],100*(1-src.measured/src[f"N{k}"]),atol=1.e-10,rtol=0.)
        assert src[f"J{k}"].eq((2*src.measured<=src[f"N{k}"])&src[f"E{k}"].le(1.)).all()
    a,b=[src.loc[src.policy.eq(key),COLUMNS].set_index("run_id").sort_index() for key in nc.PARENTS]
    assert len(a)==len(b)==n and a.index.equals(b.index)
    for key in ("initial_sha256","noise_est_pct","field_id","model","snr","kind","group","block"):
        assert a[key].eq(b[key]).all(),key
    assert len(a[a.group.eq("main")])==4800 and len(a[a.group.eq("boundary")])==1200
    assert a[a.group.eq("main")].groupby(["kind","model","snr"]).size().eq(300).all()
    if cohort=="selection":
        previous=src[src.policy.eq("low_noise_only")].set_index("run_id").sort_index()
        result=select(a,b,50)
        for key in ("measured","stage","method","stop","route_sha256","readings_sha256","J5","J10"):
            assert result[key].eq(previous[key]).all(),key
        assert result.policy.eq(previous.selected).all()
        assert (result[["E5","E10"]]-previous[["E5","E10"]]).abs().max().max()<1.e-7
    else:
        mid=a[a.group.eq("intermediate")]
        assert len(mid)==1200 and mid.snr.nunique()==165
        assert (10**(-mid.snr.astype(float)/20)).between(.003,.007).all()
    return a,b


def select(a,b,t):
    """Take an entire path at a time. t is an integer number of hundredths of a percent."""
    mask=a.noise_est_pct.le(t/100.)
    return pd.concat((b[mask],a[~mask])).sort_index()


def outcomes(x):
    ok=x.converged.eq(1)
    wrong=ok&(x.E5.gt(1.)|x.E10.gt(1.))
    both=x.J5.eq(1)&x.J10.eq(1)
    return ok,wrong,both


def stats(x):
    ok,wrong,both=outcomes(x)
    n=len(x)
    count=int(ok.sum())
    def false_rate(f):
        return 100*f.sum()/count if count else None
    d={"n":n,"improved_n":int(x.policy.eq(SPATIAL).sum()),"stage_mean":x.stage.mean(),
       "points_total":x.measured.sum(),"points_mean":x.measured.mean(),"points_median":x.measured.median(),
       "validation_mean":x.validation_n.mean(),"normal_n":count,"normal_pct":100*count/n,
       "early_n":(ok&x.stage.lt(7)).sum(),"false_any_n":wrong.sum(),"false_any_pct":false_rate(wrong),
       "joint_both_n":both.sum(),"joint_both_pct":100*both.mean(),
       "success_n":(ok&both).sum(),"success_pct":100*(ok&both).mean()}
    for k in (5,10):
        f=ok & x[f"E{k}"].gt(1.)
        j=x[f"J{k}"].eq(1)
        d.update({f"false{k}_n":f.sum(),f"false{k}_pct":false_rate(f),f"false{k}_blocks":x.loc[f,"block"].nunique(),
                  f"mean_A{k}_pct":x[f"A{k}"].mean(),f"median_A{k}_pct":x[f"A{k}"].median(),
                  f"median_E{k}_pct":x[f"E{k}"].median(),f"joint{k}_n":j.sum(),f"joint{k}_pct":100*j.mean(),
                  f"normal_joint{k}_n":(j&ok).sum(),f"normal_joint{k}_pct":100*(j&ok).mean()})
    return d


def report(table,cohort,x,threshold):
    for (group,kind),d in x.groupby(["group","kind"]):
        table.append(dict(cohort=cohort,group=group,kind=kind,threshold_pct=threshold,**stats(d)))


def group_detail(rows,cohort,d,t):
    for (g,kind,model),x in d.groupby(["group","kind","model"]):
        rows.append(dict(cohort=cohort,group=g,kind=kind,model=model,level="all",threshold_pct=t,**stats(x)))
    for (kind,snr),x in d[d.group.eq("main")].groupby(["kind","snr"]):
        rows.append(dict(cohort=cohort,group="main",kind=kind,model="all",level=snr,threshold_pct=t,**stats(x)))


def rank_values(records):
    # Higher confirmed success at BOTH k first. Never tune the candidates on the second cohort.
    main=records.query("group=='main'").set_index("threshold_pct")
    boundary=records.query("group=='boundary'").set_index("threshold_pct")
    assert len(main)==len(boundary)==9
    rank=pd.DataFrame({"main_success":main.success_n,"main_false":main.false_any_n,
                       "boundary_success":boundary.success_n,"boundary_false":boundary.false_any_n,
                       "points_total":main.points_total+boundary.points_total}).reset_index()
    rank.sort_values(["main_success","main_false","boundary_success","boundary_false","points_total","threshold_pct"],
                     ascending=[False,True,False,True,True,True],inplace=True)
    rank["rank"]=np.arange(1,len(rank)+1)
    return rank


def bootstrap(cohort,kind,scans,config):
    frames=[x[x.kind.eq(kind)] for x in scans]
    reference=frames[0]
    blocks=reference.drop_duplicates("block").sort_values("block").reset_index(drop=True)
    assert len(blocks)==165
    rng=np.random.default_rng(config["bootstrap_seed"]+int(cohort=="confirmation"))
    w=np.zeros((config["bootstrap_replicates"],len(blocks)))
    for _,part in blocks.groupby(["band","count","sigma"]):
        n=len(part)
        w[:,part.index]=rng.multinomial(n,np.full(n,1./n),len(w))
    def arrays(group):
        d=reference[reference.group.eq(group)]
        position=pd.Index(blocks.block).get_indexer(d.block)
        assert position.min()>=0
        def counts(x):
            items=x.loc[d.index]
            ok,wrong,both=outcomes(items)
            variables={"n":np.ones(len(items)),"normal_n":ok,"success_n":ok&both,"false_any_n":wrong,
                       "total":items.measured,"stage":items.stage}
            for k in (5,10):
                variables.update({f"false{k}_n":ok&items[f"E{k}"].gt(1.),f"a{k}":items[f"A{k}"],
                                  f"joint{k}":items[f"J{k}"]})
            return {key:np.bincount(position,weights=np.asarray(v,float),minlength=len(blocks)) for key,v in variables.items()}
        tables=[counts(x) for x in frames]
        out={}
        for name in tables[0]:
            sums=np.stack([t[name] for t in tables],axis=1)
            out[name]=np.vstack((sums.sum(axis=0),w@sums))
        assert (out["n"]==len(d)).all()
        return out
    intervals=[]
    raw={}
    for group in sorted(reference.group.unique()):
        z=arrays(group)
        raw[group]=z
        metrics={"points_mean":z["total"]/z["n"],"stage_mean":z["stage"]/z["n"],
                 "normal_pct":100*z["normal_n"]/z["n"],"success_pct":100*z["success_n"]/z["n"]}
        for k in (5,10):
            metrics[f"mean_A{k}_pct"]=z[f"a{k}"]/z["n"]
            metrics[f"joint{k}_pct"]=100*z[f"joint{k}"]/z["n"]
            metrics[f"false{k}_pct"]=np.divide(100*z[f"false{k}_n"],z["normal_n"],
                out=np.full_like(z["n"],np.nan),where=z["normal_n"]>0)
        for i,t in enumerate(GRID):
            for name,values in metrics.items():
                delta=values[:,i]-values[:,GRID.index(50)]
                valid=delta[1:][np.isfinite(delta[1:])]
                change=len(valid)>1 and np.ptp(valid)>1.e-10
                lo,hi=np.percentile(valid,[2.5,97.5]) if change else (None,None)
                intervals.append(dict(cohort=cohort,group=group,kind=kind,threshold_pct=t/100.,metric=name,
                    delta_vs_050=delta[0],lower95=lo,upper95=hi,valid=len(valid),constant=int(not change)))
    m,h=raw["main"],raw["boundary"]
    candidates=np.tile(GRID,(len(w)+1,1))
    winners=np.lexsort((candidates,m["total"]+h["total"],h["false_any_n"],-h["success_n"],
                         m["false_any_n"],-m["success_n"]),axis=1)[:,0]
    ranks=[dict(cohort=cohort,kind=kind,threshold_pct=t/100.,best_on_sample=int(winners[0]==i),
                won_draws=(winners[1:]==i).sum(),win_pct=100*(winners[1:]==i).mean()) for i,t in enumerate(GRID)]
    return intervals,ranks


def export(repo,out,cohorts):
    proto=json.loads((out/"raw"/"protocol.json").read_text())
    assert proto["fields"]==nc.digest(out/"raw"/"fields.json") and proto["runner"]==nc.digest(nc.HERE/"new_cohort.py")
    assert proto["locked_pct"]=={k:v/100 for k,v in nc.LOCKED.items()}
    summary,detail,intervals,ranks,bootstrap_records,errors,decisions,comparisons=[],[],[],[],[],[],[],[]
    audit={}
    choices=[]
    for cohort in cohorts:
        a,b=paired(repo,out,cohort)
        scans=[select(a,b,t) for t in GRID]
        chosen=pd.concat([scans[GRID.index(v)].query("kind==@k") for k,v in nc.LOCKED.items()]).sort_index()
        assert chosen.index.equals(a.index)
        for t,x in zip(GRID,scans,strict=True):
            report(summary,cohort,x,t/100.)
            group_detail(detail,cohort,x,t/100.)
            for (group,kind),part in x.groupby(["group","kind"]):
                r=scans[GRID.index(50)].loc[part.index]
                ok,wrong,both=outcomes(part)
                old,err,sat=outcomes(r)
                decisions.append(dict(cohort=cohort,group=group,kind=kind,threshold_pct=t/100.,
                    switched=(r.policy!=part.policy).sum(),changed_route=(r.route_sha256!=part.route_sha256).sum(),
                    additional_normal=(ok&~old).sum(),lost_normal=(old&~ok).sum(),new_false=(wrong&~err).sum(),
                    avoided_false=(err&~wrong).sum(),gained_success=(ok&both&~(old&sat)).sum(),
                    lost_success=(old&sat&~(ok&both)).sum(),fewer_points=(part.measured<r.measured).sum(),
                    more_points=(part.measured>r.measured).sum()))
        for tag,x in [("adaptive",a),("adaptive_spatial",b),("common_050",scans[GRID.index(50)]),("locked_by_type",chosen)]:
            for group,part in x.groupby("group"):
                comparisons.append(dict(cohort=cohort,group=group,kind="all",rule=tag,**stats(part)))
                for kind,sub in part.groupby("kind"):
                    comparisons.append(dict(cohort=cohort,group=group,kind=kind,rule=tag,**stats(sub)))
        for x in (a,b):
            _,wrong,_=outcomes(x)
            errors.append(x[wrong].reset_index().assign(cohort=cohort))
        paired_cols=["stage","measured","converged","A5","A10","E5","E10","J5","J10"]
        pair=a[["group","kind","model","snr","noise_est_pct"]].copy()
        pair["cohort"]=cohort
        for x,label in ((a,"base"),(b,"spatial")):
            for key in paired_cols:
                pair[key+"_"+label]=x[key]
        for t,x in zip(GRID,scans,strict=True):
            pair[f"use_spatial_{t:03d}"]=x.policy.eq(SPATIAL).astype(int)
        choices.append(pair.reset_index())
        for kind in KINDS:
            sample=pd.DataFrame(summary).query("cohort==@cohort and kind==@kind")
            rank=rank_values(sample)
            if cohort=="selection":
                assert rank.iloc[0].threshold_pct==nc.LOCKED[kind]/100.
            ranks.append(rank.assign(cohort=cohort,kind=kind))
            ci,boot=bootstrap(cohort,kind,scans,proto)
            intervals.extend(ci)
            bootstrap_records.extend(boot)
            assert next(r["threshold_pct"] for r in boot if r["best_on_sample"])==rank.iloc[0].threshold_pct
        audit[cohort]=dict(pairs=len(a),same_stage2_hashes=len(a),threshold_outcomes=9*len(a),
            distinct_complete_paths=int(len(a)+(a.route_sha256!=b.route_sha256).sum()),
            threshold_050_previously_rerun=len(a) if cohort=="selection" else 0)
    save(summary,out/"summary.csv")
    save(detail,out/"by_condition.csv")
    save(pd.concat(ranks),out/"ranking.csv")
    save(comparisons,out/"control_comparison.csv")
    save(decisions,out/"changes_vs_050.csv")
    save(pd.concat(errors),out/"false_parent_paths.csv")
    save(pd.concat(choices),out/"matched_switches.csv")
    save(intervals,out/"paired_intervals.csv")
    save(bootstrap_records,out/"ranking_stability.csv")
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(pd.concat(ranks).query("rank==1").to_string(index=False))
    print(pd.DataFrame(summary).query("group=='main'")[["cohort","kind","threshold_pct","normal_n",
        "false5_n","false10_n","points_mean","joint5_n","joint10_n","success_n"]].round(3).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=nc.HERE.parent)
    parser.add_argument("--out",type=Path,default=nc.HERE)
    parser.add_argument("--selection-only",action="store_true")
    args=parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    export(args.repo.resolve(),args.out.resolve(),["selection"] if args.selection_only else ["selection","confirmation"])
