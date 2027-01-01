"""Exercise notebook cells on matched controls. Diagnose accepted errors after the blind scan."""
import run as replay
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

import numpy as np
import pandas as pd
from analyze_stages import read, save, GROUPS, HERE


def notebook(repo, program):
    replay.setup(repo, program)
    path = program / "scan_7stage_retrain.ipynb"
    mod = types.ModuleType("notebook_validation")
    sys.modules[mod.__name__] = mod
    for i,c in enumerate(json.loads(path.read_text())["cells"]):
        if c["cell_type"] != "code":
            continue
        code="".join(c["source"])
        if "report = run_configured()" in code:
            break
        exec(compile(code,f"cell-{i}","exec"),mod.__dict__)
    replay.sim.M = replay.m = mod


def replay_one(item):
    cohort,p,policy = item
    return replay.scene(cohort,p,policy)[0]


def inspect_error(item):
    p,old = item
    m,b = replay.m,replay.sim
    grid = m.ScanGrid((b.B,b.B),(0.,1.),(0.,1.),regression_scaling="isotropic")
    core = m._joint_sample
    def wrapped(*args,**kwargs):
        sc = core(*args,**kwargs,joint_stopping="adaptive_spatial")
        coords.append(sc["history"][-1]["validation_coords"])
        return sc
    coords=[]
    kind = old["kind"]
    with patch.object(m,"_joint_sample",wrapped):
        row,_,fit,_,_ = b.blind(p,kind,int(old["run_id"][-1]),old["snr"],grid,
                                  b.noise(p,kind,grid.shape),b.rms_calibration(p,grid.x))
    for key in ("stage","measured","route_sha256","readings_sha256","stop"):
        assert row[key] == old[key]
    # Access the synthetic defect centers and field only after the controller has returned.
    xy = grid.xy(coords[0])
    side = int(np.sqrt(old["est10_N"]))
    x = np.linspace(0.,1.,side)
    energy = np.abs(fit((side,side))-b.signal(p,kind,x[None,:],x[:,None]))**2
    dist = np.full(energy.shape,np.inf)
    nearest = []
    for cx,cy,_ in p["centers"]:
        nearest.append(np.hypot(xy[:,0]-cx,xy[:,1]-cy).min())
        dist = np.minimum(dist,np.hypot(x[None,:]-cx,x[:,None]-cy))
    result = {k:old[k] for k in ("run_id","cohort","kind","model","method","snr","stage","sigma","count","est10_E_pct")}
    result["validation_n"]=len(xy)
    for multiple in (1,2,3):
        radius=multiple*p["sigma"]
        result[f"centers_hit_{multiple}sigma"]=int(np.sum(np.array(nearest)<=radius))
        result[f"squared_error_{multiple}sigma_pct"]=100*energy[dist<=radius].sum()/energy.sum()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=HERE.parent)
    parser.add_argument("--program",type=Path)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--mode",choices=("record","compare","errors","all"),default="all")
    args=parser.parse_args()
    repo=args.repo.resolve()
    program=(args.program or repo).resolve()
    out=args.out.resolve()
    replay.setup(repo,program)
    sets=replay.runner.load_fields(repo)
    sets["new"]=json.loads((HERE/"new_fields.json").read_text())
    if args.mode in ("record","all"):
        tasks=[(label,source[i],policy) for label,source in sets.items() for i in [24,75,114,276]
               for policy in ["adaptive","adaptive_spatial"]]
        with ProcessPoolExecutor(max_workers=args.workers,initializer=notebook,initargs=(repo,program)) as pool:
            records=[row for rows in pool.map(replay_one,tasks) for row in rows]
        cols=["cohort","run_id","policy","stage","stop","measured","validation_n","route_sha256","readings_sha256","est5_E_pct","est10_E_pct"]
        assert len(records)==384
        save(pd.DataFrame(records)[cols],out/"notebook_replay.csv")
        print("Completed 384 notebook scans.",flush=True)
    if args.mode=="record":
        return
    spatial=pd.concat([read(out/"raw"/f"{g}.csv") for g in GROUPS],ignore_index=True)
    if args.mode in ("compare","all"):
        keys=["run_id","policy"]
        nb=read(out/"notebook_replay.csv").set_index(keys)
        control=pd.concat([read(HERE/"reference.csv.gz"),spatial]).set_index(keys).loc[nb.index]
        assert nb.index.is_unique and len(nb)==len(control)==384
        for col in ("stage","stop","measured","validation_n","route_sha256","readings_sha256"):
            assert nb[col].eq(control[col]).all(),col
        for col in ("est5_E_pct","est10_E_pct"):
            delta=(nb[col]-control[col]).abs().max()
            assert delta < 1.e-7,delta
            print(col,"maximum absolute difference in percentage points",delta)
        print("Matched all stops, counts, route hashes and reading hashes.",flush=True)
    if args.mode in ("errors","all"):
        fields={p["field_id"]:p for label in GROUPS for p in sets[label]}
        bad=spatial[spatial.converged.eq(1)&spatial.est10_E_pct.gt(1)]
        jobs=[(fields[r["field_id"]],r) for r in bad.to_dict("records")]
        with ProcessPoolExecutor(max_workers=args.workers,initializer=replay.setup,initargs=(repo,program)) as pool:
            diagnoses=list(pool.map(inspect_error,jobs))
        save(diagnoses,out/"false_exit_diagnosis.csv")
        print("Replayed and located residuals for",len(jobs),"false exits.")

if __name__=="__main__":
    main()
