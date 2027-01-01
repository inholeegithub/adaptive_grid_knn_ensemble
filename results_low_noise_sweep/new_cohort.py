"""Run both complete blind paths on a new set of scenes after fixing the switch candidates."""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
os.environ["MPLBACKEND"]="Agg"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
SEED=364718253417
GRID=tuple(range(30,71,5))
LOCKED={"real":40,"complex":50}
PARENTS=("adaptive","adaptive_spatial")
SOURCE="71159131ecde19b0edc12fe09ca0c93c76c13ec7026c6866b8d8e36eacb61fd6"
OLD_FIELDS="8c75402e93d3ce00f537b17b451450552388f26cd3a52dd67f8faa3422d739eb"
OLD_SCANS="b7b9cf98207f6d7b22ba4f3672d5d085dd33f638c3bce7e50baa0670e7a4652e"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(repo):
    global previous,sim,m
    base=repo/"results_low_noise_validation"
    assert digest(base/"run_holdout.py")==SOURCE
    sys.path.insert(0,str(base))
    import run_holdout as previous
    previous.setup(repo)
    sim,m=previous.sim,previous.m
    assert m.REGION_LIMIT==.014 and m.JOINT_REUSE


def scenes(repo):
    old=repo/"results_low_noise_validation"/"raw"
    assert digest(old/"fields.json")==OLD_FIELDS and digest(old/"scans.csv")==OLD_SCANS
    with patch.object(previous,"SEED",SEED):
        fields=previous.new_fields(repo)
    # new_fields also checks disjointness from the first three cohorts.
    prior=json.loads((old/"fields.json").read_text())
    blocks=sorted({x["block"] for x in fields})
    assert len(blocks)==165
    rng=np.random.default_rng(477019)
    # One independently jittered ratio per stratum and one stratum per scene block.
    rates=.003+.004*(np.arange(len(blocks))+rng.random(len(blocks)))/len(blocks)
    rates=dict(zip(blocks,rng.permutation(rates),strict=True))
    for p in fields:
        p["sweep_ratio"]=float(rates[p["block"]])
        p["field_id"]="W"+p["field_id"][1:]
        p["block"]="W"+p["block"][1:]
    for key in ("alpha","beta","field_id","block","noise_seed"):
        assert not {p[key] for p in fields}.intersection(p[key] for p in prior)
    assert not {(x,y) for p in fields for x,y,_ in p["centers"]}.intersection(
        (x,y) for q in prior for x,y,_ in q["centers"])
    return fields


def levels(p):
    return [("main",s) for s in sim.LEVELS]+[("boundary",previous.BOUNDARY),
        ("intermediate",str(-20*math.log10(p["sweep_ratio"])))]


def acquire_scene(p):
    grid=m.ScanGrid((sim.B,sim.B),(0.,1.),(0.,1.),regression_scaling="isotropic")
    rms=sim.rms_calibration(p,grid.x)
    core=m._joint_sample
    stored=[]

    def instrument(g,mode,read,*args,**kwargs):
        sc=core(g,mode,read,*args,**kwargs,joint_stopping=policy)
        assert sc.get("ground_truth") is None and sc["calibration_n"]==112
        assert sc["joint_stopping"]==policy and sc["adaptive_tolerance"]==previous.runner.EXPECTED[mode]
        hist=sc["history"]
        r=hist[1]["estimated_noise_ratio"]
        assert r==sc["estimated_noise_ratio"] and np.isfinite(r)
        first=sc["coords"][:hist[1]["cum_measured"]]
        initial=sim.sha(first.astype("<i4").tobytes()+sc["measured"][tuple(first.T)].tobytes())
        if sc["stop_reason"] in sim.GOOD:
            assert hist[-1]["validation_pass"] is True and hist[-1]["frequency_change"]<=.02
        assert sc["validation_n"]==sum(h["validation_n"] for h in hist)
        for h in hist:
            if h["validation_n"]:
                assert h["frequency_change"]<=.02 and h["cum_measured"]<=h["budget"]
                if h["validation_kind"]=="regional":
                    assert policy=="adaptive_spatial" and h["validation_n"]==256
            else:
                assert h["validation_pass"] is not True
        meta.update(noise_est_pct=100*r,initial_sha256=initial,validation_n=sc["validation_n"],
                    calibration_n=sc["calibration_n"],regional_n=sum(h["validation_n"] for h in hist
                    if h["validation_kind"]=="regional"),budget=sc["budget"])
        return sc

    for kind in ("real","complex"):
        noise=sim.noise(p,kind,grid.shape)
        for group,level in levels(p):
            for model in (1,2):
                paths=[]
                for policy in PARENTS:
                    meta={}
                    with patch.object(m,"_joint_sample",instrument):
                        row,_,fit,rc,z=sim.blind(p,kind,model,level,grid,noise,rms)
                    row.update(group=group,policy=policy,**meta)
                    paths.append((row,fit,np.ravel_multi_index(rc.T,grid.shape),z))
                a,b=paths
                for k in ("run_id","initial_sha256","noise_est_pct"):
                    assert a[0][k]==b[0][k]
                shared,i,j=np.intersect1d(a[2],b[2],assume_unique=True,return_indices=True)
                assert len(shared)>=81 and np.array_equal(a[3][i],b[3][j])
                for row,fit,_,_ in paths:
                    row["common_n"]=len(shared)
                    stored.append((row,fit))
    # The physical simulation and all 48 acquisitions finish before reference scoring.
    for row,fit in stored:
        cache={}
        for k in (5,10):
            stats=m.uniform_grid_stats(row["f_hat"],row["measured"],1.,1.,k)
            row[f"N{k}"]=stats["total"]
            row[f"A{k}"]=100*(1-row["measured"]/stats["total"])
            row[f"E{k}"]=sim.score(p,row["kind"],fit,stats["nx"],cache)
            row[f"J{k}"]=int(row[f"A{k}"]>=50 and row[f"E{k}"]<=1.)
    assert len(stored)==48
    return [r for r,_ in stored]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=HERE.parent)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=14)
    args=parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled.")
    repo=args.repo.resolve()
    setup(repo)
    data=scenes(repo)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/"fields.json").write_text(json.dumps(data,indent=1)+"\n")
    protocol=dict(seed=SEED,cutoffs_pct=[i/100 for i in GRID],locked_pct={k:v/100 for k,v in LOCKED.items()},
        rank_on_previous=["max main normal and joint at both k","min main false at either k",
            "max boundary normal and joint at both k","min boundary false at either k",
            "min total points main and boundary","min cutoff"],
        program=previous.PROGRAM,runner=digest(Path(__file__)),previous_scans=OLD_SCANS,previous_fields=OLD_FIELDS,
        common_runner=SOURCE,simulator=digest(Path(sim.__file__)),fields=digest(out/"fields.json"),
        new_scenes=300,scene_blocks=165,excluded_prior_scenes=1200,parents=PARENTS,regular_snrs=sim.LEVELS,
        extra_snr=previous.BOUNDARY,intermediate="Uniformly stratified relative noise RMS 0.003 to 0.007 per block",
        intermediate_seed=477019,bootstrap_seed=33211,bootstrap_replicates=10000,threshold_A_pct=50,threshold_E_pct=1,
        workers=args.workers,blas_threads=1,platform=platform.platform(),python=platform.python_version(),
        numpy=np.__version__,scipy=sim.scipy.__version__)
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    print("Locked",digest(out/"protocol.json"),protocol["locked_pct"],flush=True)
    start=time.monotonic()
    rows=[]
    np.random.default_rng(23840).shuffle(data)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup,initargs=(repo,)) as pool:
        jobs={pool.submit(acquire_scene,x):x["field_id"] for x in data}
        for i,f in enumerate(as_completed(jobs),1):
            try:
                rows.extend(f.result())
            except BaseException:
                print("Failure",jobs[f],flush=True)
                for job in jobs:
                    job.cancel()
                raise
            if i==1 or i%15==0:
                print("scenes",i,"scans",len(rows),"seconds",round(time.monotonic()-start,1),flush=True)
    assert len(rows)==14400
    previous.write_csv(out/"scans.csv",rows)
    print("Done",len(rows),flush=True)


if __name__=="__main__":
    main()
