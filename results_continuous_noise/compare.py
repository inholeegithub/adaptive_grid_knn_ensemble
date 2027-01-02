"""Reproduce the paired noise sweep from the repository root, with no instrument calls."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median
import os
import platform
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
import scipy
import scan_7stage_retrain as scan

LEVELS = (50, 45, 40, 35, 30)
CASES = range(6, 13)
RULES = ("stagewise", "continuous_noise")
SEEDS = (202600, 302600, 402600)
TRIALS = 5


def evaluate(task):
    seed_base, db, case = task
    rows = []
    for rule in RULES:
        trials = scan.noise_benchmark(case, trials=TRIALS, seed_base=seed_base, model=2,
                                      snr_db=db, scan_order=1, smoothing="qr", signal_mode="legacy",
                                      joint_stopping=rule, budget_control=True, adaptive_stage3_grid=True)
        for r in trials:
            row = dict(seed_base=seed_base, case=case, snr_db=db, trial=r["trial"], seed=r["seed"],
                       rule=rule, readings=r["M"], stage=r["stages"], stop=r["stop"],
                       converged=r["stop"] in ("stable", "confirmed", "noise confirmed"),
                       smoothed=r["smoothing"] is not None, fit=r["method"],
                       ref_f=r["reference_f"], estimated_f=r["freq"], pooled_checks=r["pooled_checks"])
            for key in ("smoothing_noise_ratio", "prediction_tolerance", "corrected"):
                row[key+"_pct"] = 100*r[key] if r[key] is not None else None
            row["smoothing_weight"] = r["smoothing_weight"]
            if rule == "continuous_noise" and row["smoothed"]:
                assert r["pooled_checks"] in (192, 384)
                assert r["M"] >= 33**2 + r["pooled_checks"]
                assert r["prediction_tolerance"] <= scan.NRMSE_TARGET
                if row["converged"]:
                    assert r["corrected"] <= r["prediction_tolerance"]
            for k in ("5", "10"):
                N, A, E = r["N"+k], r["A"+k], r["E"+k]
                assert np.isclose(A, 100*(1-r["M"]/N)) and np.isfinite(E)
                assert r["joint"+k] == (A >= 50 and E <= 1)
                row["N"+k] = N
                row["A"+k+"_pct"] = A
                row["NRMSE"+k+"_pct"] = E
                row["joint"+k] = r["joint"+k]
            rows.append(row)
    for x, y in zip(rows[:TRIALS], rows[TRIALS:]):
        assert all(x[k] == y[k] for k in ("seed", "trial", "N5", "N10", "ref_f"))
    return rows


def summarize(rows, group_by):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in group_by), []).append(row)
    for key, group in groups.items():
        summary = dict(zip(group_by, key))
        summary.update(scans=len(group), readings_total=sum(r["readings"] for r in group))
        for k in ("readings", "stage", "A5_pct", "A10_pct", "NRMSE5_pct", "NRMSE10_pct",
                  "smoothing_noise_ratio_pct", "smoothing_weight", "prediction_tolerance_pct"):
            values = [r[k] for r in group if r[k] is not None]
            summary["median_"+k] = median(values) if values else None
        for k in ("smoothed", "converged", "joint5", "joint10"):
            summary[k] = sum(r[k] for r in group)
        for k in ("5", "10"):
            summary["avoid"+k] = sum(r["A"+k+"_pct"] >= 50 for r in group)
            summary["accurate"+k] = sum(r["NRMSE"+k+"_pct"] <= 1 for r in group)
            summary["joint"+k+"_pct"] = 100*summary["joint"+k]/len(group)
        summary["extra_noise_checks"] = sum(r["pooled_checks"] == 384 for r in group)
        summary["both_grids"] = sum(r["joint5"] and r["joint10"] for r in group)
        summary["false_stops"] = sum(r["converged"] and max(r["NRMSE5_pct"], r["NRMSE10_pct"]) > 1 for r in group)
        yield summary


def write(folder, filename, rows):
    with (folder/filename).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    tasks = list(product(SEEDS, LEVELS, CASES))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for part in pool.map(evaluate, tasks) for r in part]
    assert len(rows) == len(tasks)*TRIALS*len(RULES)
    assert set(Counter((r["snr_db"], r["seed"]) for r in rows).values()) == {2}
    summary = list(summarize(rows, ("seed_base", "snr_db", "rule")))
    write(folder, "trials.csv", rows)
    write(folder, "summary.csv", summary)
    write(folder, "by_case.csv", list(summarize(rows, ("seed_base", "snr_db", "case", "rule"))))
    info = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                architecture=platform.machine(), system=platform.platform(), workers=workers,
                threads_per_worker=1, program_sha256=sha256(Path(scan.__file__).read_bytes()).hexdigest(),
                stage_limits=scan.STAGE_TOLERANCES, target=scan.NRMSE_TARGET, frequency_limit=scan.FMAX_REL_TOL)
    (folder/"environment.json").write_text(json.dumps(info, indent=2)+"\n")
    print("Seed base, SNR, rule, total readings, median M/A5/A10/E5/E10, joint 5/10, converged, false stops, smoothing")
    for r in summary:
        print(*[round(v, 5) if isinstance(v, float) else v for v in
                (r["seed_base"], r["snr_db"], r["rule"], r["readings_total"], r["median_readings"],
                 r["median_A5_pct"], r["median_A10_pct"], r["median_NRMSE5_pct"], r["median_NRMSE10_pct"],
                 r["joint5"], r["joint10"], r["converged"], r["false_stops"], r["smoothed"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.output, args.workers)
