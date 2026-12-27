"""Inject a real, serialized per-point latency into the existing k=10 scan benchmarks."""

import argparse
import csv
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from unittest.mock import patch


def load_trials(folder, name):
    with (folder / "results" / (name + ".csv")).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def key(row):
    return int(row["case"]), row["mode"], row["model"]


def initialize(src, out, per_point):
    global bench, core, full, scan, root, routes, point_by_point
    point_by_point = per_point
    sys.path.insert(0, str(src))
    import common as bench
    import core, full

    scan = bench.scan
    root = out
    routes = {
        (scope, *key(r)): r for scope in ["core", "full"] for r in load_trials(src, scope + "_trials")
    }
    assert len(routes) == 96
    info = json.loads((src / "results" / "core_environment.json").read_text())
    bench.check_settings()
    if hashlib.sha256(Path(scan.__file__).read_bytes()).hexdigest() != info["scan_sha256"]:
        raise RuntimeError("Controller differs from the timing baseline.")
    for mode, m in [("real", 1), ("complex", 2)]:
        full.run_full(7, mode, m, 0)


def execute(task):
    n, mode, model, scope, label, rep, delay_ms, phase = task
    ref = routes[(scope, n, mode, model)]
    model_id = {v: k for k, v in scan.MODEL_NAMES.items()}[model]
    batches = []
    tic = time.perf_counter_ns
    marker = root / f"active-{os.getpid()}.txt"

    def wrap(reader):
        def delayed(x, y):
            size = int(x.size)
            due = size * delay_ms / 1000.0
            a = tic()
            values = reader(x, y)
            b = tic()
            if due > 0:
                if point_by_point:
                    for _ in range(size):
                        time.sleep(delay_ms / 1000.0)
                else:
                    time.sleep(due)
            c = tic()
            batches.append((size, a, b, c))
            return values

        return delayed

    maker = scan.make_reader

    def make(*args, **kwargs):
        reader, info = maker(*args, **kwargs)
        return wrap(reader), info

    gc.collect()
    status = dict(
        case=n,
        mode=mode,
        model=model,
        scope=scope,
        label=label,
        rep=rep,
        requested_ms=delay_ms,
        expected_s=delay_ms * int(ref["measured"]) / 1000,
        started=time.time(),
    )
    marker.write_text(json.dumps(status))
    if scope == "full":
        with patch.object(scan, "make_reader", make):
            row = full.run_full(n, mode, model_id, rep)
    else:
        grid = scan.ScanGrid(scan.k20_shape(n, mode), (0, 1), (0, 1))
        reader, _ = maker(grid, n, mode, settings=scan.antenna_settings())
        run, target, stats, _, _ = core.timed_run(grid, wrap(reader), mode, model_id, False)
        row = {**bench.keys(n, mode, model_id, rep), **bench.measurements(run), **stats}
    end = time.time()
    points = sum(b[0] for b in batches)
    assert points == row["measured"] and len(batches) == row["batches"]
    row["same_route"] = row["route_sha256"] == ref["route_sha256"]
    row["same_counts"] = points == int(ref["measured"]) and row["n10"] == int(ref["n10"])
    row["same_stop"] = row["stop"] == ref["stop"] and row["stages"] == int(ref["stages"])
    row["same_method"] = row["method"] == ref["method"] and float(ref["f_max"]) == row["f_max"]
    assert abs(row["reader_ms"] + row["overhead_ms"] - row["wall_ms"]) < 1e-5
    raw = sum(b - a for num, a, b, c in batches) / 1e6
    wait = sum(c - b for num, a, b, c in batches) / 1e6
    assert row["reader_ms"] + 1e-6 >= wait + raw and row["overhead_ms"] > 0
    row.update(
        scope=scope,
        phase=phase,
        wait_mode="point" if point_by_point else "batch",
        label=label,
        requested_ms=delay_ms,
        reader_per_point_ms=row["reader_ms"] / points,
        eval_ms=raw,
        sleep_ms=wait,
        reader_residual_ms=row["reader_ms"] - wait - raw,
        share_pct=100 * row["overhead_ms"] / row["wall_ms"],
        start_unix=status["started"],
        end_unix=end,
        pid=os.getpid(),
        threshold_1_ms=99 * row["overhead_ms"] / points,
        threshold_3_ms=97 * row["overhead_ms"] / (3 * points),
        batch_ns=batches,
    )
    file = root / f"{phase}-{scope}-{n:02d}-{mode}-{model}-{label}-r{rep}.json"
    with file.open("x") as fp:
        json.dump(row, fp)
    marker.unlink(missing_ok=True)
    return (
        n,
        mode,
        model,
        scope,
        label,
        round(delay_ms, 5),
        round(row["reader_per_point_ms"], 5),
        round(row["share_pct"], 4),
        round(row["overhead_ms"], 3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path, help="Original scan_timing directory")
    parser.add_argument("out", type=Path)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--scope", choices=["core", "full", "both"], default="both")
    parser.add_argument("--phase", default="test")
    parser.add_argument(
        "--trials",
        nargs="+",
        default=["ms1", "p3", "p1"],
        help="ms1 for 1 ms added per reading, p3 and p1 for threshold attempts, or CSV job list via --plan",
    )
    parser.add_argument("--plan", type=Path)
    parser.add_argument(
        "--per-point",
        action="store_true",
        help="One sleep per reading instead of one sleep for the summed delay of the batch.",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=0,
        help="Limit jobs per worker before recycling it. Zero keeps the worker pool.",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cases", nargs="+", type=int, default=list(range(1, 13)))
    parser.add_argument("--order", choices=["long", "random"], default="long")
    args = parser.parse_args()
    if not args.phase or not args.phase.replace("-", "").replace("_", "").isalnum():
        parser.error("Use an alphanumeric phase name.")
    src = args.timing.resolve()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    os.environ.setdefault("MPLCONFIGDIR", str(out / "mplcache"))
    sys.path.insert(0, str(src))
    import common

    common.require_new(out, args.phase + "_environment.json")
    common.environment(out, args.phase)
    total = []
    if args.plan:
        for r in csv.DictReader(args.plan.open(encoding="utf-8-sig")):
            task = (
                *key(r),
                r["scope"],
                r["label"],
                int(r["repeat"]),
                float(r["requested_ms"]),
                args.phase,
            )
            total.append((float(r["estimated_s"]), task))
    else:
        for rep in range(1, args.repeat + 1):
            for r in load_trials(src, "summary"):
                n, mode, model = key(r)
                if n not in args.cases:
                    continue
                for scope in ["core", "full"] if args.scope == "both" else [args.scope]:
                    overhead = float(r[scope + "_ms"])
                    points = int(float(r["measured"]))
                    for label in args.trials:
                        if label.startswith("ms"):
                            delay = float(label[2:])
                        else:
                            p = float(label[1:])
                            assert label.startswith("p") and 0 < p < 100
                            delay = (100 - p) * overhead / (p * points)
                        assert math.isfinite(delay) and delay >= 0
                        total.append(
                            (
                                (overhead + points * delay) / 1000,
                                (n, mode, model, scope, label, rep, delay, args.phase),
                            )
                        )
    if not total or args.parallel < 1 or args.chunk < 0:
        parser.error("Provide at least one task, a positive worker count and a nonnegative chunk size.")
    seen = set()
    for _, job in total:
        n, mode, model, scope, label, rep, delay, phase = job
        if any(
            not t or not t.replace("-", "").replace("_", "").replace(".", "").isalnum()
            for t in (phase, label)
        ):
            parser.error("Use alphanumeric phase and label names or numeric delay labels.")
        if not (
            1 <= n <= 12
            and mode in ("real", "complex")
            and model in ("Multi-KNN", "Multi-RBF")
            and scope in ("core", "full")
            and math.isfinite(delay)
            and delay >= 0
            and rep >= 1
        ):
            parser.error("Invalid task in the scan schedule.")
        if job[:6] in seen:
            parser.error("Each condition, label and repetition must be unique.")
        seen.add(job[:6])
    if args.order == "long":
        total.sort(key=lambda it: -it[0])
    else:
        random.Random(22047).shuffle(total)
    print(
        "jobs",
        len(total),
        "serial budget seconds",
        round(sum(v for v, _ in total), 2),
        "longest",
        round(max(v for v, _ in total), 2),
        "start",
        time.time(),
        flush=True,
    )
    if args.chunk:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            args.parallel,
            initializer=initialize,
            initargs=(src, out, args.per_point),
            maxtasksperchild=args.chunk,
        ) as pool:
            for i, r in enumerate(
                pool.imap_unordered(execute, [task for _, task in total], chunksize=1), 1
            ):
                print(time.strftime("%H:%M:%S"), i, len(total), *r, flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=args.parallel,
            mp_context=mp.get_context("spawn"),
            initializer=initialize,
            initargs=(src, out, args.per_point),
        ) as pool:
            fs = [pool.submit(execute, task) for _, task in total]
            for i, f in enumerate(as_completed(fs), 1):
                print(time.strftime("%H:%M:%S"), i, len(total), *f.result(), flush=True)
    print("finished", time.time(), flush=True)


if __name__ == "__main__":
    main()
