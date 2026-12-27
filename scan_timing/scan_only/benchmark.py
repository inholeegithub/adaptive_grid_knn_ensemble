"""Time no-reference acquisition through the stop decision with one OpenBLAS thread."""
import argparse
import csv
import inspect
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path)
parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1],
                    help="Directory containing the scan_timing benchmark helpers")
parser.add_argument("--rounds", type=int, default=6)
parser.add_argument("--delay-ms", type=float, default=1.0)
args = parser.parse_args()
if args.rounds < 1 or args.delay_ms <= 0:
    parser.error("Positive repeat count and delay required")
sys.path.insert(0, str(args.source.resolve()))
from common import MS, add_rows, conditions, environment, keys, measurements, now, np, scan

def forbidden(*a, **kw):
    raise RuntimeError("A validation or post-scan diagnostic was requested")

def controller():
    src = inspect.getsource(scan._joint_sample)
    anchor = "    if reuse and surface is checked_surface:\n"
    if src.count(anchor) != 1:
        raise RuntimeError("Check the stop boundary before running on a different controller")
    ns = dict(vars(scan), _stop_clock=now, _stop_stamps=[])
    code = src.replace(anchor, "    _stop_stamps.append(_stop_clock())\n" + anchor)
    exec(compile(code, "<stop-clock>", "exec"), ns)
    return ns["_joint_sample"], ns["_stop_stamps"]

def setup(n, mode):
    grid = scan.ScanGrid(scan.k20_shape(n, mode), (0, 1), (0, 1))
    reader, _ = scan.make_reader(grid, n, mode, settings=scan.antenna_settings())
    return grid, reader

def adaptive(n, mode, m, rep, delay):
    grid, reader = setup(n, mode)
    stamps.clear()
    batches = []
    def acquire(stage, rc):
        x, y = grid.xy(rc).T
        t = now()
        values = reader(x, y)
        te = now()
        if delay:
            time.sleep(len(rc) * delay / 1000)
        end = now()
        batches.append((len(rc), t, te, end))
        return values

    start = now()
    run = sample(grid, mode, acquire, m, 4, scan.RBF_MEMBERS, .99, 0, "all",
                 None, None, 2048, cubic_backend="hybrid", reuse=True)
    returned = now()
    spec = run["grid_k10"]
    target = run["joint_surface"]((spec["ny"], spec["nx"]))
    finish = now()
    stop, = stamps
    vals = measurements(run)
    count = vals["measured"]
    if not (sum(x[0] for x in batches) == count and stop > batches[-1][-1]
            and finish > returned >= stop and target.size == vals["n10"]
            and np.isfinite(target).all() and run.get("ground_truth") is None):
        raise RuntimeError("Check count, stop boundary or output")
    read = sum(e - t for number, t, te, e in batches)
    evaluation = sum(te - t for number, t, te, e in batches)
    control = stop - start - read
    if not control > 0:
        raise RuntimeError("Nonpositive control time")
    row = dict(**keys(n, mode, m, rep), **vals, requested_ms=delay,
               batches=len(batches), eval_ms=evaluation/MS, delay_block_ms=(read-evaluation)/MS,
               acquisition_ms=read/MS, effective_ms=read/(MS*count), control_ms=control/MS,
               decision_after_last_read_ms=(stop-batches[-1][-1])/MS,
               scan_wall_ms=(stop-start)/MS, post_stop_ms=(returned-stop)/MS,
               output_ms=(finish-returned)/MS, core_overhead_ms=(finish-start-read)/MS,
               core_wall_ms=(finish-start)/MS, share_pct=100*control/(stop-start),
               modeled_speedup=vals["n10"]*read/(count*(stop-start)))
    return row, spec

def uniform_case5(pair, spec):
    # Independent timed raster acquisition. Discard each batch immediately.
    # Keep the call count and requested per-point delay equal to the adaptive run.
    grid, reader = setup(5, "complex")
    target = scan.ScanGrid((spec["ny"], spec["nx"]), grid.x_range, grid.y_range)
    total, calls, delay = spec["total"], pair["batches"], pair["requested_ms"]
    bounds = np.linspace(0, total, calls + 1, dtype=int)
    read = evaluation = count = 0
    start = now()
    for a, b in zip(bounds[:-1], bounds[1:]):
        iy, ix = np.divmod(np.arange(a, b), spec["nx"])
        x, y = target.x[ix], target.y[iy]
        t = now()
        values = reader(x, y)
        te = now()
        time.sleep(len(ix) * delay / 1000)
        end = now()
        read += end - t
        evaluation += te - t
        if not np.isfinite(values).all():
            raise RuntimeError("Invalid raster measurement")
        count += values.size
        del values
    wall = now() - start
    if count != total:
        raise RuntimeError("Incomplete raster")
    return dict(case=5, mode="complex", model="Multi-RBF", requested_ms=delay,
                batches_each=calls, uniform_n=total, uniform_eval_ms=evaluation/MS,
                uniform_acquisition_ms=read/MS, uniform_wall_ms=wall/MS,
                uniform_effective_ms=read/(MS*total), adaptive_m=pair["measured"],
                adaptive_acquisition_ms=pair["acquisition_ms"], adaptive_wall_ms=pair["scan_wall_ms"],
                adaptive_effective_ms=pair["effective_ms"], wall_speedup=wall/(MS*pair["scan_wall_ms"]))

if __name__ == "__main__":
    args.out.mkdir(parents=True, exist_ok=False)
    environment(args.out, "scan")
    with ExitStack() as stack:
        for name in ("_score_scan", "_fill_reference", "_reference_k10", "_joint_detail",
                     "_apply_probe_refit", "_evaluate_k10", "_audit_scan", "_component_scores",
                     "estimate_ground_truth_f_max"):
            stack.enter_context(patch.object(scan, name, forbidden))
        sample, stamps = controller()
        jobs = conditions(range(1, 13))
        for job in jobs:
            adaptive(*job, 0, 0)
        print("Warmup complete", flush=True)
        for rep in range(1, args.rounds + 1):
            order = jobs.copy()
            random.Random(3127 + rep).shuffle(order)
            for job in order:
                row, _ = adaptive(*job, rep, 0)
                add_rows(args.out / "trials.csv", [row])
            print("Completed round", rep, flush=True)
        order = jobs.copy()
        random.Random(9021).shuffle(order)
        order.remove((5, "complex", 2))
        order.append((5, "complex", 2))
        for index, job in enumerate(order, 1):
            row, spec = adaptive(*job, 1, args.delay_ms)
            add_rows(args.out / "delay.csv", [row])
            if index % 6 == 0:
                print("Delayed scans", index, flush=True)
        print("Timing separate uniform scan for Case 5", flush=True)
        result = uniform_case5(row, spec)
        add_rows(args.out / "uniform_case5.csv", [result])
        print(result, flush=True)
