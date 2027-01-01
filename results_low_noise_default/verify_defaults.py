"""Replay the locked low-noise sweep with the shipping defaults, without passing a rule."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT/"results_generalization"), str(ROOT/"results_adaptive_by_type")]
import blind_scan as sim
import numpy as np

CUTOFF = {"real": .004, "complex": .005}
BASE = {"real": .0075, "complex": .003}
COHORTS = {"selection": "results_low_noise_validation", "confirmation": "results_low_noise_sweep"}
NOTEBOOK_SCENES = {1, 17, 51, 72, 73, 101, 146, 177, 201, 244, 278, 300}


def setup(notebook):
    global scan
    if notebook:
        from test_defaults import notebook_module
        scan = notebook_module()
    else:
        import scan_7stage_retrain as scan
    sim.M = scan
    assert scan.JOINT_STOPPING == "low_noise_only"
    assert scan.LOW_NOISE_THRESHOLD_BY_TYPE == CUTOFF
    assert scan.ADAPTIVE_TOLERANCE_BY_TYPE == BASE and scan.ADAPTIVE_TOLERANCE is None
    assert all(t["num_threads"] == 1 for t in sim.threadpool_info() if t["user_api"] == "blas")


def jobs(notebook):
    for cohort, folder in COHORTS.items():
        base = ROOT / folder / "raw"
        scenes = {p["field_id"]: p for p in json.loads((base/"fields.json").read_text())}
        cases = {key: {} for key in scenes}
        with (base/"scans.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["policy"] != "adaptive":
                    continue
                cases[row["field_id"]][row["run_id"]] = (row["kind"], int(row["run_id"][-1]), row["snr"])
        for fid, p in scenes.items():
            if notebook and int(fid[1:]) not in NOTEBOOK_SCENES:
                continue
            args = list(cases[fid].values())
            assert len(args) == (20 if cohort=="selection" else 24)
            yield cohort, p, args


def replay(job):
    cohort, p, cases = job
    grid = scan.ScanGrid((sim.B,sim.B), (0.,1.), (0.,1.), regression_scaling="isotropic")
    rms = sim.rms_calibration(p, grid.x)
    noise = {kind: sim.noise(p,kind,grid.shape) for kind in CUTOFF}
    acquired = []
    core = scan._joint_sample

    def observe(*args, **kwargs):
        assert "joint_stopping" not in kwargs and "adaptive_tolerance" not in kwargs
        output = core(*args, **kwargs)
        history = output["history"]
        assert output["requested_joint_stopping"] == history[0]["joint_stopping"] == "low_noise_only"
        assert output["low_noise_threshold"] == CUTOFF[kind] and output["adaptive_tolerance"] == BASE[kind]
        assert output["calibration_n"] == 112 and output["validation_n"] == sum(h["validation_n"] for h in history)
        assert history[1]["estimated_noise_ratio"] == output["estimated_noise_ratio"]
        assert all(h["joint_stopping"] == output["joint_stopping"] for h in history[1:])
        if output["stop_reason"] in sim.GOOD:
            assert history[-1]["validation_pass"] and history[-1]["frequency_change"] <= .02
        record.update(selected=output["joint_stopping"], noise_est_pct=100*output["estimated_noise_ratio"],
                      cutoff_pct=100*output["low_noise_threshold"], validation_n=output["validation_n"])
        return output

    for kind, model, level in cases:
        record = {}
        with patch.object(scan,"_joint_sample",observe):
            row, _, fit, _, _ = sim.blind(p,kind,model,level,grid,noise[kind],rms)
        record.update(cohort=cohort, **row)
        acquired.append((record, fit))

    for row, fit in acquired:
        cache = {}
        for k in (5,10):
            stats = scan.uniform_grid_stats(row["f_hat"],row["measured"],1.,1.,k)
            row[f"N{k}"] = stats["total"]
            row[f"A{k}"] = 100*(1-row["measured"]/stats["total"])
            row[f"E{k}"] = sim.score(p,row["kind"],fit,stats["nx"],cache)
            row[f"J{k}"] = int(row[f"A{k}"] >= 50 and row[f"E{k}"] <= 1)
    return [r for r, _ in acquired]


def verify(rows, notebook, out):
    import pandas as pd
    sys.path.insert(0, str(ROOT / "results_low_noise_sweep"))
    import sweep
    data = pd.DataFrame(rows).set_index("run_id").sort_index()
    assert data.index.is_unique and len(data) == (528 if notebook else 13200)
    summary = []
    for cohort in COHORTS:
        a, b = sweep.paired(ROOT, ROOT/"results_low_noise_sweep", cohort)
        want = pd.concat([sweep.select(a,b,int(round(value*10000))).loc[a.kind.eq(kind)]
                          for kind,value in CUTOFF.items()]).sort_index()
        if notebook:
            want = want[want.field_id.str[1:].astype(int).isin(NOTEBOOK_SCENES)]
        actual = data[data.cohort.eq(cohort)]
        assert actual.index.equals(want.index)
        assert actual.selected.eq(want.policy).all()
        data.loc[actual.index,"group"] = want.group
        for key in ("kind","model","snr","stage","stop","measured","converged","method","validation_n",
                    "route_sha256","readings_sha256","N5","N10","J5","J10"):
            mismatch = actual[key].ne(want[key])
            assert not mismatch.any(), (key,actual.index[mismatch][:10])
        for key in ("noise_est_pct","f_hat","A5","A10","E5","E10"):
            diff = (actual[key]-want[key]).abs()
            assert diff.max() < (1.e-7 if key.startswith("E") else 1.e-10), (key,diff.idxmax(),diff.max())
            if key.startswith("E"):
                data.loc[actual.index,f"abs_diff_{key}_pp"] = diff
    data["policy"] = data.selected
    for (cohort,group,kind), part in data.groupby(["cohort","group","kind"]):
        summary.append(dict(cohort=cohort,group=group,kind=kind,threshold_pct=100*CUTOFF[kind],**sweep.stats(part)))
    prefix = "notebook" if notebook else "script"
    sweep.save(summary, out/f"{prefix}_summary.csv")
    data.drop(columns="policy").reset_index().to_csv(out/f"{prefix}_scans.csv",index=False,encoding="utf-8-sig")
    meta = dict(scans=len(data), fields=int(data.field_id.nunique()), source=prefix,
                controller_sha256=sha256((ROOT/("scan_7stage_retrain.ipynb" if notebook else "scan_7stage_retrain.py")).read_bytes()).hexdigest(),
                cutoffs=CUTOFF, max_error_difference_pp=float(data[["abs_diff_E5_pp","abs_diff_E10_pp"]].max().max()),
                matching_routes=len(data), matching_readings=len(data), matching_stops=len(data),
                matching_point_counts=len(data), matching_joint_outcomes=len(data))
    (out/f"{prefix}_audit.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=14)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled.")
    args.out.mkdir(parents=True,exist_ok=True)
    work = list(jobs(args.notebook))
    random.Random(3487).shuffle(work)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup,initargs=(args.notebook,)) as pool:
        futures = [pool.submit(replay,w) for w in work]
        for i,f in enumerate(as_completed(futures),1):
            try:
                rows.extend(f.result())
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
            if i==1 or i%40==0 or i==len(work):
                print(i,"scenes",len(rows),"scans",flush=True)
    verify(rows,args.notebook,args.out)


if __name__ == "__main__":
    main()
