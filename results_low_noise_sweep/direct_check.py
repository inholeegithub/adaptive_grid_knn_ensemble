"""Rerun both sides of every Stage 2 cutoff with the live conditional scanner."""
import new_cohort as nc
import sweep
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import argparse
import json
from pathlib import Path
import numpy as np


def check(job):
    cohort, t, side, p, expected, different=job
    m,sim=nc.m,nc.sim
    cutoff=t/10000.
    with patch.object(nc.previous,"CUTOFF",cutoff):
        code=nc.previous.conditional_code(m)
    loc={}
    exec(compile(code,"<test selector>","exec"),vars(m),loc)
    conditional=loc["_joint_sample"]
    kind=expected["kind"]
    grid=m.ScanGrid((sim.B,sim.B),(0.,1.),(0.,1.),regression_scaling="isotropic")
    dev=sim.noise(p,kind,grid.shape)
    rms=sim.rms_calibration(p,grid.x)
    def acquire(*args,**kwargs):
        sc=conditional(*args,**kwargs,joint_stopping="adaptive_spatial")
        assert sc.get("ground_truth") is None
        r=sc["history"][1]["estimated_noise_ratio"]
        assert abs(r*100-expected["noise_est_pct"])<1.e-11
        assert (r<=cutoff)==(side=="below")
        assert sc["joint_stopping"]==expected["policy"]
        assert all(h["joint_stopping"]==expected["policy"] for h in sc["history"][1:])
        assert sc["validation_n"]==expected["validation_n"]
        return sc
    with patch.object(m,"_joint_sample",acquire):
        row,_,fit,_,_=sim.blind(p,kind,int(expected["run_id"][-1]),expected["snr"],grid,dev,rms)
    for key in ("run_id","stage","measured","stop","method","route_sha256","readings_sha256"):
        assert row[key]==expected[key],(key,row[key],expected[key])
    out=dict(cohort=cohort,threshold_pct=t/100.,side=side,parents_have_different_routes=different,
             **{key:expected[key] for key in ("run_id","kind","model","group","noise_est_pct","policy","measured",
             "stage","stop","route_sha256","readings_sha256")})
    cache={}
    for k in (5,10):
        stats=m.uniform_grid_stats(row["f_hat"],row["measured"],1.,1.,k)
        assert stats["total"]==expected[f"N{k}"]
        diff=abs(sim.score(p,kind,fit,stats["nx"],cache)-expected[f"E{k}"])
        assert diff<1.e-7
        out[f"abs_diff_E{k}_pp"]=diff
    return out


def tasks(repo,out):
    for name in ("selection","confirmation"):
        path=repo/"results_low_noise_validation" if name=="selection" else out
        fields={p["field_id"]:p for p in json.loads((path/"raw"/"fields.json").read_text())}
        a,b=sweep.paired(repo,out,name)
        for t in nc.GRID:
            for (kind,model),d in a.groupby(["kind","model"]):
                near=d.noise_est_pct-t/100.
                for side,mask,source in (("below",near<=0,b),("above",near>0,a)):
                    key=near[mask].abs().idxmin()
                    row=source.loc[key].to_dict()
                    row["run_id"]=key
                    diff=int(a.loc[key,"route_sha256"]!=b.loc[key,"route_sha256"])
                    yield name,t,side,fields[row["field_id"]],row,diff


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=nc.HERE.parent)
    parser.add_argument("--out",type=Path,default=nc.HERE)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    repo,out=args.repo.resolve(),args.out.resolve()
    jobs=list(tasks(repo,out))
    assert len(jobs)==144
    with ProcessPoolExecutor(max_workers=args.workers,initializer=nc.setup,initargs=(repo,)) as workers:
        results=list(workers.map(check,jobs))
    sweep.save(results,out/"direct_checks.csv")
    print("Verified",len(results),"conditional scans,",sum(r["parents_have_different_routes"] for r in results),
          "with distinct parent routes. Max NRMSE difference in percentage points",
          max(r[f"abs_diff_E{k}_pp"] for r in results for k in (5,10)))
