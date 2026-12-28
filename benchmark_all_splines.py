"""Compare all three Joint Scan cubic policies on the 12 paper cases.

Run with OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1 and VECLIB_MAXIMUM_THREADS=1.
Only the simulated controller and target prediction are timed. No plots or
diagnostic ensemble refits are included. References are evaluated after timing.
"""
import argparse
import csv
from itertools import permutations
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
import scipy.linalg
from threadpoolctl import threadpool_info

import scan_7stage_retrain as scan
from benchmark_case5_splines import BACKENDS, add_policy_option, nrmse_pct, run_once


def check_threads():
    pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
    if not pools or any(p["internal_api"] != "openblas" or p["num_threads"] != 1 for p in pools):
        raise RuntimeError("Start Python with OPENBLAS_NUM_THREADS=1 and single-threaded OpenBLAS for NumPy and SciPy.")
    print(platform.platform(), "Python", platform.python_version(), "NumPy", np.__version__,
          "SciPy", scipy.__version__, "OpenBLAS", [(p["version"], p["num_threads"]) for p in pools])


def case_rows(number, mode, rounds, *, original_policy=False):
    grid = scan.input_grid(number, mode)
    read, _ = scan.make_reader(grid, number, mode, settings=scan.antenna_settings())
    truth, targets = None, {}
    orders = list(permutations(BACKENDS))
    for model in scan.BENCHMARK_MODELS:
        reference = None
        for trial in range(rounds+1):
            order = orders[(trial-1) % len(orders)]
            for position, backend in enumerate(order, 1):
                run, target, total_ms, cubic_ms, stages_ms = run_once(
                    grid, read, backend, mode=mode, model=model, original_policy=original_policy)
                if truth is None:
                    truth = scan._fill_reference(run, read, independent=True)
                if target.shape not in targets:
                    out = grid.output_grid(target.shape)
                    ref = dict(grid=grid, mask=run["mask"], ground_truth=truth)
                    targets[target.shape] = scan._reference_k10(ref, out, read)[0]
                if trial == 0:
                    del run, target
                    continue
                history = run["history"]
                frequencies = [h["stage_fmax"] for h in history]
                methods = [h["method"] for h in history]
                if reference is None:
                    reference = (run["coords"], run["stages"], frequencies, methods, target.shape)
                coords, stages, freq, fitted, shape = reference
                same_route = np.array_equal(coords, run["coords"]) and np.array_equal(stages, run["stages"])
                if run["n_measured"] != run["mask"].sum():
                    raise RuntimeError("Inconsistent measurement count.")
                check = history[-1]["check_nrmse"]
                row = dict(case=number, mode=mode, model=scan.MODEL_NAMES[model], backend=backend,
                           early_local=run["early_local"], adaptive_order=run["adaptive_order"],
                           joint_reuse=run["joint_reuse"], round=trial, order=position, openblas_threads=1,
                           scan_ms=total_ms, cubic_ms=cubic_ms,
                           input_nrmse_pct=nrmse_pct(run["accelerated_final"], truth),
                           target_nrmse_pct=nrmse_pct(target, targets[target.shape]),
                           prediction_pct=100*check if check is not None else None,
                           input_side=grid.nx, output_side=target.shape[1],
                           input_ny=grid.ny, input_nx=grid.nx, output_ny=target.shape[0], output_nx=target.shape[1], measurements=run["n_measured"],
                           last_stage=len(history), stop=run["stop_reason"], final_method=run["joint_method"],
                           f_max=run["f_max"], same_route=same_route, same_grid=shape == target.shape,
                           same_frequencies=freq == frequencies, same_methods=fitted == methods,
                           final_cubic_ms=max(0., cubic_ms-sum(stages_ms)))
                for h, ms in zip(history, stages_ms, strict=True):
                    prefix = f"stage{h['stage']}_"
                    row[prefix+"method"] = h["method"]
                    row[prefix+"cubic_backend"] = h["timed_cubic"]
                    row[prefix+"cubic_ms"] = ms
                    row[prefix+"f_max"] = h["stage_fmax"]
                    err = h["check_nrmse"]
                    row[prefix+"prediction_pct"] = 100*err if err is not None else None
                if not all(np.isfinite(row[k]) for k in ("input_nrmse_pct", "target_nrmse_pct", "scan_ms", "cubic_ms")):
                    raise RuntimeError("Non-finite results")
                del run, target
                yield row


def summarize(source, destination):
    """Report time quartiles and the observed NRMSE range for every policy."""
    groups = {}
    keys = ("case", "mode", "model", "backend")
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        keys += tuple(k for k in ("early_local", "adaptive_order", "joint_reuse") if k in reader.fieldnames)
        for row in reader:
            groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    summaries = []
    for key, runs in groups.items():
        result = dict(zip(keys, key), runs=len(runs))
        for name in ("input_side", "output_side", "input_ny", "input_nx", "output_ny", "output_nx", "measurements", "last_stage", "final_method", "stop", "f_max"):
            result[name] = " | ".join(dict.fromkeys(r[name] for r in runs))
        for name in ("same_route", "same_grid", "same_frequencies", "same_methods"):
            result[name] = all(r[name] == "True" for r in runs)
        for metric in ("scan_ms", "cubic_ms", "input_nrmse_pct", "target_nrmse_pct", "prediction_pct"):
            values = [float(r[metric]) for r in runs if r[metric]]
            if metric.endswith("_ms"):
                suffix, levels = ("q1", "median", "q3"), [25, 50, 75]
            else:
                suffix, levels = ("min", "median", "max"), [0, 50, 100]
            stats = np.percentile(values, levels) if values else [None] * 3
            for label, value in zip(suffix, stats, strict=True):
                result[metric+"_"+label] = value
        summaries.append(result)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_option(parser)
    parser.add_argument("--rounds", type=int, default=6, help="Use multiples of six to balance all permutations.")
    parser.add_argument("--cases", type=int, nargs="+", choices=scan.BENCHMARK_IDS, default=scan.BENCHMARK_IDS)
    parser.add_argument("--csv", type=Path, default=Path("all_spline_trials.csv"))
    parser.add_argument("--summary", type=Path, help="Optional summary with one row per case, mode, model and policy.")
    args = parser.parse_args()
    if args.summary and args.csv.resolve() == args.summary.resolve():
        parser.error("Choose different paths for the raw records and the summary.")
    if args.rounds < 1:
        parser.error("Choose a positive number of rounds.")
    check_threads()
    start = perf_counter()
    with args.csv.open("w", newline="", encoding="utf-8") as output:
        writer = None
        for number in args.cases:
            for mode in scan.BENCHMARK_MODES:
                rows = list(case_rows(number, mode, args.rounds, original_policy=args.original_policy))
                if writer is None:
                    fields = [key for key in rows[0] if not key.startswith("stage")]
                    fields.extend(f"stage{i}_{key}" for i in range(1, 8)
                                  for key in ("method", "cubic_backend", "cubic_ms", "f_max", "prediction_pct"))
                    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                output.flush()
                times = [np.median([r["scan_ms"] for r in rows if r["backend"] == b]) for b in BACKENDS]
                print(f"{perf_counter()-start:.1f}s case {number} {mode} ({len(rows)} runs)",
                      "scan ms", np.round(times, 2), "max target %", max(r["target_nrmse_pct"] for r in rows),
                      "same route", all(r["same_route"] for r in rows), flush=True)
    if args.summary:
        summarize(args.csv, args.summary)


if __name__ == "__main__":
    main()
