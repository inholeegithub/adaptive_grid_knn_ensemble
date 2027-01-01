"""Locked, paired blind test of three adaptive stopping policies."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import inspect
import json
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch
import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 927413502001
CUTOFF = .005
BOUNDARY = "46.020599913279625"
POLICIES = ("adaptive","adaptive_spatial","low_noise_only")
PROGRAM = "1bf7d42469930541be2e04beb7c2805ee8c9d8292e10bb749c02e8c82f0c83f5"
PREVIOUS = "c0d328de172ca7e02cc8ae2fa43be702e096fcf5d7987fa7b4f8e897e18a4502"
SETUP = "43b8c12e41174d5e53740c6e6d9f57e91b4c28acfbe0bdae4bc38940fad9858b"


def conditional_code(module):
    """Insert one choice after calibration and before the first eligible check."""
    source = inspect.getsource(module._joint_sample)
    anchor = "        if relative_noise is not None:\n            primary_tol = confirm_tol = min("
    assert source.count(anchor)==1
    branch = (f"        spatial = relative_noise is not None and relative_noise <= {CUTOFF!r}\n"
              '        rule = "adaptive_spatial" if spatial else "adaptive"\n')
    return source.replace(anchor,branch+anchor)


def setup(repo):
    global runner, sim, m, conditional
    sys.path.insert(0,str(repo/"results_adaptive_by_type"))
    import rerun as runner
    assert runner.digest(Path(runner.__file__))==SETUP
    assert runner.digest(repo/"scan_7stage_retrain.py")==PROGRAM
    runner.setup(repo,repo)
    sim,m = runner.b, runner.scan
    loc={}
    exec(compile(conditional_code(m),"<conditional Joint Scan>","exec"),vars(m),loc)
    conditional=loc["_joint_sample"]


def new_fields(repo):
    old=runner.load_fields(repo)
    previous=repo/"results_stage_validation"/"new_fields.json"
    assert runner.digest(previous)==PREVIOUS
    old["third"]=json.loads(previous.read_text())
    sim.SEED=SEED
    fields=sim.design()
    for p in fields:
        p["field_id"]="V"+p["field_id"][1:]
        p["block"]="V-"+p["block"]
    assert len(fields)==300 and len({p["block"] for p in fields})==165
    for name,cohort in old.items():
        assert len(cohort)==300
        for p,q in zip(fields,cohort,strict=True):
            assert all(p[k]==q[k] for k in ("band","count","sigma","location","rep"))
        for key in ("alpha","beta","noise_seed","field_id","block"):
            assert not {p[key] for p in fields}.intersection(q[key] for q in cohort), (name,key)
        assert not {(x,y) for p in fields for x,y,_ in p["centers"]}.intersection(
            (x,y) for q in cohort for x,y,_ in q["centers"])
    return fields


def scan_scene(p):
    grid=m.ScanGrid((sim.B,sim.B),(0.,1.),(0.,1.),regression_scaling="isotropic")
    rms=sim.rms_calibration(p,grid.x)
    core=m._joint_sample
    output,logs=[],[]

    def instrument(g,mode,read,*args,**kwargs):
        # Each scan starts at Stage 1. Only the internal Stage 2 estimate is used to switch.
        controller=conditional if policy=="low_noise_only" else core
        requested="adaptive_spatial" if policy=="low_noise_only" else policy
        sc=controller(g,mode,read,*args,**kwargs,joint_stopping=requested)
        assert sc.get("ground_truth") is None
        assert sc["adaptive_tolerance"]==runner.EXPECTED[mode] and sc["calibration_n"]==112
        hist=sc["history"]
        r=hist[1]["estimated_noise_ratio"]
        assert r is not None and np.isfinite(r) and r==sc["estimated_noise_ratio"]
        expected=("adaptive_spatial" if r<=CUTOFF else "adaptive") if policy=="low_noise_only" else policy
        assert sc["joint_stopping"]==expected and all(h["joint_stopping"]==expected for h in hist[1:])
        first=sc["coords"][:hist[1]["cum_measured"]]
        initial=sim.sha(first.astype("<i4").tobytes()+sc["measured"][tuple(first.T)].tobytes())
        if sc["stop_reason"] in sim.GOOD:
            assert hist[-1]["validation_pass"] is True and hist[-1]["frequency_change"]<=.02
        assert sc["validation_n"]==sum(h["validation_n"] for h in hist)
        for h in hist:
            n=h["validation_n"]
            if n:
                v=h["validation_coords"]
                assert n==len(v) and np.array_equal(v,h["batches"][-1])
                assert h["cum_measured"]<=h["budget"] and h["frequency_change"]<=.02
                passed=h["validation_score"] is not None and h["validation_score"]<=h["validation_limit"]
                if h["validation_kind"]=="regional":
                    assert n==256 and expected=="adaptive_spatial"
                    assert np.array_equal(((v+1)*16-1)//grid.shape,np.indices((16,16)).reshape(2,-1).T)
                    passed=passed and h["validation_worst"]<=m.REGION_LIMIT
                else:
                    assert 24<=n<=168
                assert passed==h["validation_pass"]
            else:
                assert h["validation_pass"] is not True
            stage_log.append(dict(test=h["validation_kind"],validation_n=n,raw_pct=runner.pc(h["validation_nrmse"]),
                tested_pct=runner.pc(h["validation_score"]),worst_pct=runner.pc(h["validation_worst"]),
                limit_pct=runner.pc(h["validation_limit"]),bend_pct=runner.pc(h["validation_bend"]),
                sigma_used=h["validation_sigma"],accepted=h["validation_pass"]))
        meta.update(selected=expected,initial_sha256=initial,noise_est_pct=100*r,calibration_n=sc["calibration_n"],
                    validation_n=sc["validation_n"],budget=sc["budget"],base_pct=100*sc["adaptive_tolerance"])
        return sc

    for kind in ("real","complex"):
        dev=sim.noise(p,kind,grid.shape)
        for level in (*sim.LEVELS,BOUNDARY):
            for model in (1,2):
                group="boundary" if level==BOUNDARY else "main"
                variants={}
                for policy in POLICIES:
                    meta,stage_log={},[]
                    with patch.object(m,"_joint_sample",instrument):
                        row,history,fit,rc,z=sim.blind(p,kind,model,level,grid,dev,rms)
                    row.update(group=group,policy=policy,**meta)
                    variants[policy]=(row,fit,rc,z)
                    for step,state in zip(history,stage_log,strict=True):
                        logs.append(dict(group=group,policy=policy,**step,**state))
                a,b,c=[variants[policy][0] for policy in POLICIES]
                assert a["initial_sha256"]==b["initial_sha256"]==c["initial_sha256"]
                assert a["noise_est_pct"]==b["noise_est_pct"]==c["noise_est_pct"]
                picked=variants[c["selected"]][0]
                for key in ("stage","stop","measured","validation_n","method","route_sha256","readings_sha256"):
                    assert c[key]==picked[key], (c["run_id"],key,c[key],picked[key])
                # Identical synthetic instrument readings on shared sites of both parent paths.
                _,_,ra,za=variants["adaptive"]
                _,_,rb,zb=variants["adaptive_spatial"]
                common,ia,ib=np.intersect1d(np.ravel_multi_index(ra.T,grid.shape),np.ravel_multi_index(rb.T,grid.shape),
                                            assume_unique=True,return_indices=True)
                assert len(common)>=81 and np.array_equal(za[ia],zb[ib])
                for row,fit,_,_ in variants.values():
                    row["common_n"]=len(common)
                    output.append((row,fit))
    # All 60 scans of this scene finish before the first full reference evaluation.
    for row,fit in output:
        cache={}
        for k in (5,10):
            s=m.uniform_grid_stats(row["f_hat"],row["measured"],1.,1.,k)
            row[f"N{k}"]=s["total"]
            row[f"A{k}"]=100*(1-row["measured"]/s["total"])
            row[f"E{k}"]=sim.score(p,row["kind"],fit,s["nx"],cache)
            row[f"J{k}"]=int(row[f"A{k}"]>=50 and row[f"E{k}"]<=1)
    assert len(output)==60
    return [r for r,_ in output],logs


def write_csv(path,rows):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda x:(x["group"],x["run_id"],x["policy"],x["stage"])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=HERE.parent)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=14)
    args=parser.parse_args()
    if not __debug__:
        parser.error("Assertions are required for the blind acquisition audit.")
    repo=args.repo.resolve()
    setup(repo)
    scenes=new_fields(repo)
    out=args.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    (out/"fields.json").write_text(json.dumps(scenes,indent=1)+"\n")
    protocol=dict(seed=SEED,cutoff_fraction=CUTOFF,policy_order=POLICIES,primary_levels=sim.LEVELS,
                  extra_snr=BOUNDARY,n_scenes=len(scenes),n_blocks=165,geometry=[563,563],controllers_per_condition=3,
                  expected_primary_per_policy=4800,expected_boundary_per_policy=1200,
                  metrics=dict(accuracy_pct=1.,avoidance_pct=50.,k=[5,10],normal_stops=sorted(sim.GOOD)),
                  bootstrapping=dict(seed=56403,draws=10000,unit="block",strata=["band","count","sigma"]),
                  disjoint_from_scenes=900,prior=[*runner.FIELDS.values(),["results_stage_validation/new_fields.json",PREVIOUS]],
                  program_sha256=PROGRAM,simulator_sha256=runner.digest(Path(sim.__file__)),
                  launcher_sha256=runner.digest(Path(__file__)),setup_sha256=SETUP,
                  test_fields_sha256=runner.digest(out/"fields.json"),conditional_sha256=sim.sha(conditional_code(m).encode()),
                  workers=args.workers,blas_threads=1,python=platform.python_version(),platform=platform.platform(),
                  numpy=np.__version__,scipy=sim.scipy.__version__)
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    print("Locked",runner.digest(out/"protocol.json"),"fields",protocol["test_fields_sha256"],flush=True)
    start=time.monotonic()
    np.random.default_rng(20531).shuffle(scenes)
    rows,histories=[],[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup,initargs=(repo,)) as pool:
        jobs={pool.submit(scan_scene,p):p["field_id"] for p in scenes}
        for i,job in enumerate(as_completed(jobs),1):
            try:
                r,h=job.result()
            except BaseException:
                print("Check scene",jobs[job],flush=True)
                for j in jobs:
                    j.cancel()
                raise
            rows.extend(r)
            histories.extend(h)
            if i==1 or i%10==0:
                print("scenes",i,"scans",len(rows),"seconds",round(time.monotonic()-start,1),flush=True)
    assert len(rows)==18000
    write_csv(out/"scans.csv",rows)
    write_csv(out/"stages.csv",histories)
    print("Verified",len(rows),"complete scans and",len(histories),"stage records.",flush=True)


if __name__=="__main__":
    main()
