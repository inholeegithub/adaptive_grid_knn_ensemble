"""Compare regression coordinate transforms on rectangular domains using simulated data only."""
import argparse
import csv
import gc
from pathlib import Path

import numpy as np

import scan_7stage_retrain as scan


SPANS = {"16x9": (16 / 9, 1.), "4x6": (1., 6 / 4)}
METHODS = ("minmax", "standard", "isotropic")


def domains(aspect):
    return tuple((.5 - length / 2, .5 + length / 2) for length in SPANS[aspect])


def joint(aspect, case, kind):
    xr, yr = domains(aspect)
    for method in METHODS:
        pair, _ = scan.joint_benchmark_pair(case, kind, x_range=xr, y_range=yr, regression_scaling=method)
        for result in pair:
            assert result["regression_scaling"] == method
            row = dict(aspect=aspect, case=case, kind=kind, model=result["model"], scaling=method)
            for k in ("x0", "x1", "y0", "y1", "nx", "ny", "k10_nx", "k10_ny", "measured",
                      "stages", "stop", "f_max", "interpolation", "avoidance_pct",
                      "frequency_error_pct", "budget_excess", "strict_pass"):
                row[k] = result[k]
            row.update(target_pct=100 * result["nrmse_k10"], input_pct=100 * result["nrmse_final"],
                       unseen_pct=100 * result["nrmse_unseen"],
                       converged=result["stop"] in ("stable", "confirmed", "noise confirmed"))
            yield row
        gc.collect()


def fixed(aspect, case, kind, repetitions):
    """Use identical training and test positions for each model, without phase correction or reconstruction."""
    xr, yr = domains(aspect)
    grids = {method: scan.input_grid(case, kind, x_range=xr, y_range=yr, regression_scaling=method)
             for method in METHODS}
    base = grids["minmax"]
    read, _ = scan.make_reader(base, case, kind, settings=scan.antenna_settings())
    train_count, test_count = 1024, 4096
    stride = max(1, round(min(base.shape) / np.sqrt(train_count)))
    for trial in range(repetitions):
        seed = 2026 + case + 1000 * trial
        rng = np.random.default_rng(seed)
        ids = rng.choice(base.nx * base.ny, train_count + test_count, replace=False)
        rc = np.column_stack(np.unravel_index(ids, base.shape))
        train, test = rc[:train_count], rc[train_count:]
        z, ref = read(*base.xy(train).T), read(*base.xy(test).T)
        for m in scan.BENCHMARK_MODELS:
            for method, grid in grids.items():
                # An extra RBF control preserves the physical area of a Min-Max kernel contour.
                flags = (False, True) if m == 2 and method != "minmax" else (False,)
                for matched in flags:
                    factor = 1.
                    if matched:
                        features = scan.RegressionCoordinates(grid, train)
                        reference = 1 / min(grid.intervals)
                        width = reference * np.sqrt(np.prod(np.asarray(grid.lengths) / features.scale))
                        factor = width / max(features.step)
                    reg = scan._new_ensemble(grid, dict(selected=0, parameters=[]),
                                             m, stride * factor, scan.RBF_MEMBERS)
                    reg.fit(train, z, stage=1)
                    pred, _, dist = reg.predict_points(test)
                    err = 100 * scan._relative_error(pred, ref)
                    if not np.isfinite(err) or np.min(dist) <= 0:
                        raise RuntimeError("Nonfinite predictions or train/test overlap.")
                    yield dict(aspect=aspect, case=case, kind=kind, model=scan.MODEL_NAMES[m],
                               scaling=method, nx=grid.nx, ny=grid.ny, train=train_count, test=test_count,
                               stride=stride, seed=seed, trial=trial + 1, x_scale=reg.features.scale[1],
                               y_scale=reg.features.scale[0], matched_area=matched,
                               width_factor=factor, nrmse_pct=err)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aspect", nargs="+", choices=SPANS, default=list(SPANS))
    parser.add_argument("--task", choices=("joint", "fixed", "both"), default="both")
    parser.add_argument("--cases", type=int, nargs="+", choices=scan.BENCHMARK_IDS, default=scan.BENCHMARK_IDS)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("scaling_run"))
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = ("joint", "fixed") if args.task == "both" else (args.task,)
    for aspect in args.aspect:
        for task in tasks:
            path = args.output / f"{aspect}_{task}.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as output:
                writer = None
                for case in args.cases:
                    for kind in scan.BENCHMARK_MODES:
                        rows = (joint(aspect, case, kind) if task == "joint" else
                                fixed(aspect, case, kind, args.repetitions))
                        for row in rows:
                            if writer is None:
                                writer = csv.DictWriter(output, fieldnames=row, lineterminator="\n")
                                writer.writeheader()
                            writer.writerow(row)
                        output.flush()
                        print(aspect, task, case, kind, flush=True)


if __name__ == "__main__":
    main()
