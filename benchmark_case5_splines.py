"""Compare cubic splines on complex Case 5 with the Multi-RBF joint controller.

Run python benchmark_case5_splines.py --rounds 24 --csv case5.csv.
Each round runs all three policies. The six permutations rotate the run order.
Set OPENBLAS_NUM_THREADS (or the local BLAS equivalent) before launching Python.
Times include spline construction and evaluation. Reference calculations, plotting
and the optional diagnostic ensemble refit are outside the scan timer.
"""
import argparse
import csv
from itertools import permutations
import os
from pathlib import Path
import platform
from time import perf_counter
from unittest.mock import patch

import numpy as np
import scipy

import scan_7stage_retrain as scan


BACKENDS = ("make_interp_spline", "RectBivariateSpline", "hybrid")


def run_once(grid, read, backend, *, mode="complex", model=2, reuse=False):
    """Keep reuse off for the historical three-spline comparisons unless explicitly enabled."""
    build = scan._tensor_spline
    cubic = 0.0
    checkpoints = []
    active = set()

    def checkpoint(h):
        checkpoints.append(cubic)
        h["timed_cubic"] = "+".join(sorted(active))
        active.clear()

    def acquire(stage, rc):
        return read(*grid.xy(rc).T)

    def timed(function, *args, **kwargs):
        nonlocal cubic
        start = perf_counter()
        result = function(*args, **kwargs)
        cubic += perf_counter() - start
        return result

    def instrument(axes, values, degree, cubic_backend):
        if degree != 3:
            return build(axes, values, degree, cubic_backend)
        spline = timed(build, axes, values, degree, cubic_backend)
        used = cubic_backend if min(map(len, axes)) >= 4 else "make_interp_spline"

        def evaluate(*args, **kwargs):
            active.add(used)
            return timed(spline, *args, **kwargs)
        return evaluate

    with patch.object(scan, "_tensor_spline", instrument):
        start = perf_counter()
        result = scan._joint_sample(grid, mode, acquire, model, 4, scan.RBF_MEMBERS, .99,
                                    0, "all", None, None, 2048, cubic_backend=backend,
                                    on_stage=checkpoint, reuse=reuse)
        spec = result["grid_k10"]
        target = result["joint_surface"]((spec["ny"], spec["nx"]))
        total = perf_counter() - start
    return result, target, 1000 * total, 1000 * cubic, np.diff([0, *checkpoints]) * 1000


def nrmse_pct(estimate, reference):
    # Use direct sums here so that validation between trials starts no BLAS work.
    return 100 * np.sqrt(np.sum(np.abs(estimate - reference)**2) / np.sum(np.abs(reference)**2))


def benchmark(rounds, backends=BACKENDS):
    grid = scan.ScanGrid(scan.k20_shape(5, "complex"), (0, 1), (0, 1))
    read, _ = scan.make_reader(grid, 5, "complex", settings=scan.antenna_settings())
    rows = []
    orders = list(permutations(backends))
    for trial in range(-2, rounds):
        order = orders[trial % len(orders)]
        for position, backend in enumerate(order, 1):
            run, target, total_ms, cubic_ms, stages_ms = run_once(grid, read, backend)
            if trial < 0:
                continue
            if not rows:
                truth = scan._fill_reference(run, read, independent=True)
                out = scan.ScanGrid(target.shape, (0, 1), (0, 1), prediction_only=True)
                target_truth = read(out.x[None, :], out.y[:, None])
                coords, stages = run["coords"], run["stages"]
            if target.shape != target_truth.shape:
                raise RuntimeError("Output grids differ. Compare both fits on a common grid.")
            same = np.array_equal(coords, run["coords"]) and np.array_equal(stages, run["stages"])
            row = dict(openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS", ""),
                       round=trial+1, order=position, backend=backend, cubic_ms=cubic_ms,
                       scan_ms=total_ms, measurements=run["n_measured"], same_route=same,
                       stop=run["stop_reason"], final_method=run["joint_method"], output_side=target.shape[0],
                       input_nrmse_pct=nrmse_pct(run["accelerated_final"], truth),
                       target_nrmse_pct=nrmse_pct(target, target_truth))
            for h, ms in zip(run["history"], stages_ms, strict=True):
                prefix = f"stage{h['stage']}_"
                row[prefix+"cubic_backend"] = h["timed_cubic"]
                row[prefix+"cubic_ms"] = ms
                row[prefix+"f_max"] = h["stage_fmax"]
                error = h["check_nrmse"]
                row[prefix+"prediction_pct"] = None if error is None else 100*error
                row[prefix+"map_pct"] = nrmse_pct(h["mu_map"], truth)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    counts = parser.add_mutually_exclusive_group()
    counts.add_argument("--rounds", type=int, default=24, help="Trials per method (multiples of six balance all orders).")
    counts.add_argument("--pairs", type=int, help="Run just the original two fixed policies.")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    backends = BACKENDS if args.pairs is None else BACKENDS[:2]
    rounds = args.rounds if args.pairs is None else args.pairs
    if rounds < 1:
        parser.error("Choose a positive number of runs.")
    print(platform.platform(), platform.python_version(), np.__version__, scipy.__version__)
    rows = benchmark(rounds, backends)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("Same coordinates in the same stages and order:", all(r["same_route"] for r in rows))
    for backend in backends:
        group = [r for r in rows if r["backend"] == backend]
        print(backend, len(group), "runs,", group[0]["measurements"], "readings")
        for key in ("cubic_ms", "scan_ms", "input_nrmse_pct", "target_nrmse_pct"):
            q1, median, q3 = np.percentile([r[key] for r in group], [25, 50, 75])
            print(f"  {key}: median {median:.9g} (Q1 {q1:.9g}, Q3 {q3:.9g})")


if __name__ == "__main__":
    main()
