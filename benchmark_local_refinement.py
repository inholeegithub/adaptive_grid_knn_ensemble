"""Compare the original local policy with the scan defaults on the 12 built-in fields.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python benchmark_local_refinement.py --output results_local_default

By default both scans receive identical simulated readings at shared coordinates.
Use --independent to reevaluate each requested batch separately.
Use --paper to add the two optional order-selection policies on local scans.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import scan_7stage_retrain as scan
from benchmark_all_splines import check_threads


def pct(x):
    return None if x is None else float(x) * 100


def acquire_scan(grid, mode, read, model, early, adaptive, *, observations=None):
    received = []

    def acquire(stage, rc):
        received.append(rc)
        if observations is None:
            return read(*grid.xy(rc).T)
        values = observations[tuple(rc.T)]
        missing = ~np.isfinite(values)
        if missing.any():
            values[missing] = read(*grid.xy(rc[missing]).T)
        return values

    result = scan._joint_sample(
        grid, mode, acquire, model, 4, scan.RBF_MEMBERS, .99, 0, "all", None, None, 2048,
        early_local=early, adaptive_order=adaptive)
    coords = result["coords"]
    if not (np.array_equal(np.vstack(received), coords) and
            len(coords) == result["n_measured"] == np.count_nonzero(result["mask"])
            == len(np.unique(coords, axis=0)) == sum(h["new_measured"] for h in result["history"])):
        raise RuntimeError("Reading count or acquisition order mismatch.")
    return result


def evaluate(run, truth, reference_frequency, target, target_truth):
    # Full references are never passed to the scanner. Both policies use the same grids.
    spec = run["grid_k10"]
    if target.shape != (spec["ny"], spec["nx"]):
        raise ValueError("Output grids differ. Compare both methods on a shared grid before reporting.")
    delta = 100 * abs(run["f_max"] / reference_frequency - 1)
    run.update(has_ground_truth=True, ground_truth=truth, ground_truth_k10=target_truth,
               f_max_truth=reference_frequency, f_max_relative_error_pct=delta, prediction_grid_k10=target)
    scan._audit_scan(run)
    a = run["audit"]
    last = run["history"][-1]
    metrics = dict(stage=last["stage"], measurements=run["n_measured"],
                   input_nrmse_pct=pct(a["nrmse_final"]), target_nrmse_pct=pct(a["nrmse_k10"]),
                   unseen_nrmse_pct=pct(a["nrmse_unseen"]), check_nrmse_pct=pct(last["check_nrmse"]),
                   stop=run["stop_reason"], method=run["joint_method"], f_max=run["f_max"],
                   frequency_error_pct=delta, A10_pct=pct(run["avoidance_ratio"]),
                   A10_reference_pct=a["truth_avoidance_pct"], strict_pass=a["strict_pass"])
    if run["mode"] == "complex":
        pred = run["accelerated_final"]
        wrapped = np.angle(pred * np.conj(truth))
        metrics["amplitude_rmse"] = scan._rmse(abs(pred), abs(truth))
        metrics["wrapped_phase_rmse_rad"] = scan.component_rmse(wrapped[abs(truth) > 0])
    else:
        metrics.update(amplitude_rmse=None, wrapped_phase_rmse_rad=None)
    return metrics


def experiment(number, mode, comparison, stages, policies, *, paper=False, independent=False):
    grid = scan.input_grid(number, mode)
    read, _ = scan.make_reader(grid, number, mode, settings=scan.antenna_settings())
    truth = None
    for model in scan.BENCHMARK_MODELS:
        key = dict(case=number, field=mode, model=scan.MODEL_NAMES[model])
        results = {}
        settings = [("original", False, False), ("default", None, None)]
        observations = None
        for name, early, adaptive in settings:
            run = acquire_scan(grid, mode, read, model, early, adaptive, observations=observations)
            if truth is None:
                truth = scan._fill_reference(run, read, independent=True)
                reference_frequency = scan.estimate_ground_truth_f_max(truth, *grid.lengths)
                spec = run["grid_k10"]
                target = grid.output_grid((spec["ny"], spec["nx"]))
                run["ground_truth"] = truth
                target_truth = scan._reference_k10(run, target, read)[0]
            metrics = evaluate(run, truth, reference_frequency, target, target_truth)
            metrics.update(early_local=run["early_local"], adaptive_order=run["adaptive_order"])
            results[name] = metrics
            policies.append(dict(**key, policy=name, **metrics))
            for h in run["history"]:
                errors = h.get("transfer_nrmse", {})
                stages.append(dict(**key, policy=name, stage=h["stage"], method=h["method"],
                                   new=h["new_measured"], cumulative=h["cum_measured"],
                                   transfer_degree=h.get("transfer_degree"), selection_points=h.get("transfer_n", 0),
                                   cubic_nrmse_pct=pct(errors.get(3)), quintic_nrmse_pct=pct(errors.get(5)),
                                   check_points=h["checked"], check_nrmse_pct=pct(h["check_nrmse"]),
                                   f_max=h["stage_fmax"], frequency_change_pct=pct(h["frequency_change"])))
            if name == "original":
                coords = run["coords"]
                if not independent:
                    observations = run["measured"]
                if paper and run["local_min_stage"] is not None:
                    # Separate the two changes only on paths that actually use local refinement.
                    settings.extend([("order_only", False, True), ("revised", True, True)])
            elif name == "default":
                same_route = np.array_equal(coords, run["coords"])
                same_prefix = np.array_equal(coords[:run["n_measured"]], run["coords"])
            del run
        old, new = results["original"], results["default"]
        saved = old["measurements"] - new["measurements"]
        row = dict(**key, input_side=grid.nx, target_side=target.nx,
                   input_ny=grid.ny, input_nx=grid.nx, target_ny=target.ny, target_nx=target.nx)
        for metric in old:
            row["original_" + metric] = old[metric]
            row["default_" + metric] = new[metric]
        row.update(shared_readings=not independent, default_is_prefix=same_prefix)
        row.update(saved_readings=saved, saved_pct=100 * saved / old["measurements"],
                   input_change_pp=new["input_nrmse_pct"] - old["input_nrmse_pct"],
                   target_change_pp=new["target_nrmse_pct"] - old["target_nrmse_pct"],
                   same_route=same_route)
        comparison.append(row)
        print(f"{number:2} {mode:7} {key['model']}  "
              f"S{old['stage']} -> S{new['stage']}  M {old['measurements']} -> {new['measurements']}  "
              f"input NRMSE {old['input_nrmse_pct']:.7g}% -> {new['input_nrmse_pct']:.7g}%  "
              f"strict {old['strict_pass']} -> {new['strict_pass']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paper", action="store_true",
                      help="Also evaluate order selection with both stopping rules on local scans.")
    mode.add_argument("--independent", action="store_true",
                      help="Evaluate shared positions independently in each scan.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("results_local_refinement" if args.paper else "results_local_default")
        if args.independent:
            args.output = args.output / "independent"
    check_threads()
    comparison, stages, policies = [], [], []
    for number in scan.BENCHMARK_IDS:
        for mode in scan.BENCHMARK_MODES:
            experiment(number, mode, comparison, stages, policies, paper=args.paper, independent=args.independent)
    scan.check_benchmark_coverage([dict(option=r["case"], value_type=r["field"], model=r["model"])
                                   for r in comparison])
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("comparison", comparison), ("stages", stages), ("policies", policies)):
        with (args.output / (filename + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for name in ("original", "default"):
        samples = sum(r[name + "_measurements"] for r in comparison)
        passed = sum(r[name + "_strict_pass"] for r in comparison)
        print(f"{name}: {samples:,} readings, {passed}/{len(comparison)} passed strict validation")


if __name__ == "__main__":
    main()
