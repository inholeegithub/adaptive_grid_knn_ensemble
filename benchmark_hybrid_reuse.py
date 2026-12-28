"""Paired Hybrid runs with and without reuse on the paper grids, with one OpenBLAS thread."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

import scan_7stage_retrain as scan
from benchmark_all_splines import check_threads
from benchmark_case5_splines import add_policy_option, nrmse_pct, run_once


def case_pairs(number, mode, rounds, *, original_policy=False):
    grid = scan.input_grid(number, mode)
    read, _ = scan.make_reader(grid, number, mode, settings=scan.antenna_settings())
    truth = None
    targets = {}
    for model in scan.BENCHMARK_MODELS:
        for trial in range(rounds + 1):
            order = (False, True) if trial % 2 else (True, False)
            row = dict(case=number, mode=mode, model=scan.MODEL_NAMES[model], round=trial,
                       first="reuse" if order[0] else "original", openblas_threads=1,
                       input_side=grid.nx, input_ny=grid.ny, input_nx=grid.nx)
            pair = {}
            for reuse in order:
                run, target, elapsed, cubic, _ = run_once(grid, read, "hybrid", mode=mode,
                                                         model=model, reuse=reuse, original_policy=original_policy)
                if run["joint_reuse"] != reuse or run["n_measured"] != int(run["mask"].sum()):
                    raise RuntimeError("Unexpected reuse setting or inconsistent sample count.")
                if truth is None:
                    truth = scan._fill_reference(run, read, independent=True)
                if target.shape not in targets:
                    out = grid.output_grid(target.shape)
                    ref = dict(grid=grid, mask=run["mask"], ground_truth=truth)
                    targets[target.shape] = scan._reference_k10(ref, out, read)[0]
                if trial == 0:
                    del run, target
                    continue
                for key in ("early_local", "adaptive_order"):
                    if row.setdefault(key, run[key]) != run[key]:
                        raise RuntimeError("The paired runs used different local refinement policies.")
                hist = run["history"]
                check = hist[-1]["check_nrmse"]
                field = run["accelerated_final"]
                if np.shares_memory(field, hist[-1]["mu_map"]):
                    raise RuntimeError("Input prediction aliases the corrected spectral field.")
                values = dict(scan_ms=elapsed, freq_ms=1000 * run["timing"]["frequency"],
                              cubic_ms=cubic, input_nrmse_pct=nrmse_pct(field, truth),
                              target_nrmse_pct=nrmse_pct(target, targets[target.shape]),
                              prediction_pct=100 * check if check is not None else None,
                              measurements=run["n_measured"], last_stage=len(hist),
                              stop=run["stop_reason"], output_side=target.shape[1],
                              output_ny=target.shape[0], output_nx=target.shape[1],
                              f_max=run["f_max"], final_method=run["joint_method"])
                if not all(np.isfinite(v) for v in values.values() if isinstance(v, (float, np.floating))):
                    raise ValueError("Nonfinite result")
                name = "reuse" if reuse else "original"
                row.update({name + "_" + k: v for k, v in values.items()})
                pair[name] = dict(coords=run["coords"], stages=run["stages"], field=field, target=target,
                                  stop=run["stop_reason"], freq=[h["stage_fmax"] for h in hist],
                                  methods=[h["method"] for h in hist], checks=[h["check_nrmse"] for h in hist])
                del run, hist, field, target
            if trial == 0:
                continue
            a, b = pair["original"], pair["reuse"]
            row["same_route"] = all(np.array_equal(a[k], b[k]) for k in ("coords", "stages"))
            for k in ("stop", "freq", "methods", "checks"):
                row["same_" + k] = a[k] == b[k]
            row["same_grid"] = a["target"].shape == b["target"].shape
            for key, label in (("field", "input"), ("target", "target")):
                row["same_" + label] = np.array_equal(a[key], b[key])
                row["delta_" + label + "_nrmse_pp"] = (row["reuse_" + label + "_nrmse_pct"]
                                                        - row["original_" + label + "_nrmse_pct"])
            del a, b, pair
            if not row["same_grid"]:
                raise ValueError("The output grids changed. Evaluate the predictions on a shared grid.")
            yield row


def summarize(rows):
    groups = defaultdict(list)
    keys = ("case", "mode", "model", "early_local", "adaptive_order")
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)
    for key, runs in groups.items():
        out = dict(zip(keys, key), pairs=len(runs), input_side=runs[0]["input_side"],
                   input_ny=runs[0]["input_ny"], input_nx=runs[0]["input_nx"])
        for policy in ("original", "reuse"):
            for metric in ("scan_ms", "freq_ms", "cubic_ms", "input_nrmse_pct", "target_nrmse_pct",
                           "prediction_pct"):
                name = policy + "_" + metric
                vals = [r[name] for r in runs if r[name] is not None]
                out[name] = np.median(vals) if vals else None
                if metric == "scan_ms":
                    out[name+"_q1"], out[name+"_q3"] = np.percentile(vals, [25, 75])
            for key in ("measurements", "last_stage", "stop", "output_side", "output_ny", "output_nx", "final_method"):
                name = policy + "_" + key
                out[name] = " | ".join(dict.fromkeys(str(r[name]) for r in runs))
        out["saved_ms"] = out["original_scan_ms"] - out["reuse_scan_ms"]
        out["reduction_pct"] = 100 * out["saved_ms"] / out["original_scan_ms"]
        out["faster_pairs"] = sum(r["reuse_scan_ms"] < r["original_scan_ms"] for r in runs)
        for k in runs[0]:
            if k.startswith("same_"):
                out[k] = sum(r[k] for r in runs)
            elif k.startswith("delta_"):
                out["max_abs_" + k] = max(abs(r[k]) for r in runs)
        yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_option(parser)
    parser.add_argument("--rounds", type=int, default=6, help="Even number of pairs per case, mode and ensemble.")
    parser.add_argument("--cases", type=int, nargs="+", choices=scan.BENCHMARK_IDS, default=scan.BENCHMARK_IDS)
    parser.add_argument("--csv", type=Path, default=Path("hybrid_reuse_trials.csv"))
    parser.add_argument("--summary", type=Path, default=Path("hybrid_reuse_summary.csv"))
    args = parser.parse_args()
    if args.rounds <= 0 or args.rounds % 2 or len(set(args.cases)) != len(args.cases):
        parser.error("Choose unique cases and a positive even number of rounds.")
    if args.csv.resolve() == args.summary.resolve():
        parser.error("The trial and summary files must differ.")
    check_threads()
    start = perf_counter()
    rows = []
    with args.csv.open("w", newline="", encoding="utf-8") as raw:
        for case in args.cases:
            for mode in scan.BENCHMARK_MODES:
                batch = list(case_pairs(case, mode, args.rounds, original_policy=args.original_policy))
                if not rows:
                    writer = csv.DictWriter(raw, fieldnames=batch[0].keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(batch)
                rows.extend(batch)
                raw.flush()
                stats = list(summarize(batch))
                totals = [sum(s[p + "_scan_ms"] for s in stats) for p in ("original", "reuse")]
                print(f"{perf_counter()-start:.1f}s {case:2} {mode:7} {totals[0]:8.2f} -> {totals[1]:8.2f} ms",
                      "matching targets", sum(r["same_target"] for r in batch), "/", len(batch), flush=True)
    summary = list(summarize(rows))
    with args.summary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    t, u = [sum(r[p + "_scan_ms"] for r in summary) for p in ("original", "reuse")]
    print(f"{len(rows)} pairs, sum of medians {t:.2f} -> {u:.2f} ms, reduction {100*(1-u/t):.3f}%")


if __name__ == "__main__":
    main()
