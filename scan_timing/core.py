"""Compare lightly timed and instrumented Hybrid scans, including the k=10 output."""
import argparse
from contextlib import nullcontext
from time import process_time_ns

from common import (MS, Counter, Path, add_rows, conditions, environment, keys,
                    measurements, now, np, random, require_new, scan)
from meter import BINS, GROUPS, Meter, timed_sample


def elapsed(c):
    groups = {name: sum(c[k] for k in members) for name, members in GROUPS.items()}
    if sum(groups.values()) + c["reader"] != sum(c.values()):
        raise RuntimeError("Time accounting failed.")
    return {k + "_ms": v/MS for k, v in {**{k: c[k] for k in BINS}, **groups}.items()}


def timed_run(grid, reader, mode, m, profile=False):
    meter = Meter() if profile else None
    intervals = []

    def acquire(stage, rc):
        x, y = grid.xy(rc).T
        t = now()
        values = reader(x, y)
        end = now()
        if meter:
            meter.switch("reader", stamp=t)
            meter.switch("route", stamp=end)
        intervals.append((t, end, stage, len(rc)))
        return values

    context = timed_sample(meter) if profile else nullcontext(scan._joint_sample)
    with context as sample:
        cpu = process_time_ns()
        if meter:
            meter.start()
            t = meter.first
        else:
            t = now()
        run = sample(grid, mode, acquire, m, 4, scan.RBF_MEMBERS, .99, 0, "all", None, None,
                     2048, cubic_backend="hybrid", reuse=True)
        spec = run["grid_k10"]
        shape = (spec["ny"], spec["nx"])
        if meter:
            meter.switch("output")
            surface = run["joint_surface"]
            target = getattr(surface, "__wrapped__", surface)(shape)
            wall = meter.finish()
        else:
            target = run["joint_surface"](shape)
            wall = now() - t
        cpu = process_time_ns() - cpu

    if sum(k[3] for k in intervals) != run["n_measured"] or not np.isfinite(target).all():
        raise RuntimeError("Invalid measured count or target.")
    reader_ns = sum(b-a for a, b, _, _ in intervals)
    gaps = [a - prev for (a, _, _, _), prev in zip(intervals, [t] + [x[1] for x in intervals[:-1]])]
    tail = t + wall - intervals[-1][1]
    if sum(gaps) + tail != wall - reader_ns:
        raise RuntimeError("Command latency and tail do not reconcile.")
    stats = dict(wall_ms=wall/MS, cpu_ms=cpu/MS, reader_ms=reader_ns/MS,
                 overhead_ms=(wall-reader_ns)/MS, batches=len(intervals), first_ms=gaps[0]/MS,
                 gaps_ms=sum(gaps[1:])/MS, max_gap_ms=max(gaps[1:])/MS, tail_ms=tail/MS)
    return run, target, stats, meter, intervals


def stage_rows(identity, run, meter, intervals):
    rows = []
    for i, h in list(enumerate(run["history"], 1)) + [(0, None)]:
        c = meter.ns[i]
        q = meter.calls[i]
        n = sum(k[3] for k in intervals if k[2] == i)
        if n != (h["new_measured"] if h else 0):
            raise RuntimeError("Incorrect stage count.")
        rows.append(dict(**identity, stage=i, method=h["method"] if h else "finish",
                         new_points=n, cum_points=h["cum_measured"] if h else run["n_measured"],
                         pool_points=meter.pool_size[i], batches=sum(x[2] == i for x in intervals),
                         fft1_calls=q["fft1"], fft2_calls=q["fft2"], order_calls=q["order"],
                         predict_calls=q["predict"], overhead_ms=(sum(c.values())-c["reader"])/MS,
                         **elapsed(c)))
    if sum(r["fft2_calls"] for r in rows) != len(run["history"]) or sum(r["order_calls"] for r in rows) != 1:
        raise RuntimeError("Unexpected FFT or reuse count.")
    return rows


def compare(a, b):
    x, y = a[0], b[0]
    return dict(same_route=int(all(np.array_equal(x[k], y[k]) for k in ("coords", "stages"))),
                same_stop=int(x["stop_reason"] == y["stop_reason"]),
                same_fmax=int([h["stage_fmax"] for h in x["history"]] ==
                              [h["stage_fmax"] for h in y["history"]]),
                same_input=int(np.array_equal(x["accelerated_final"], y["accelerated_final"])),
                same_output=int(np.array_equal(a[1], b[1])),
                output_delta_pct=(100*scan._relative_error(b[1], a[1])
                                  if a[1].shape == b[1].shape else None))


def replay(grid, baseline, mode, m):
    # Replay only previously requested batches. Check the coordinates after timing.
    original = baseline[0]
    slices = []
    start = 0
    for _, _, _, size in baseline[4]:
        rc = original["coords"][start:start+size]
        slices.append((grid.xy(rc).T, original["measured"][tuple(rc.T)]))
        start += size
    lookup = iter(slices)

    def read(x, y):
        (sx, sy), v = next(lookup)
        if not np.array_equal(x, sx) or not np.array_equal(y, sy):
            raise ValueError("Batch changed during replay.")
        return v

    try:
        run = timed_run(grid, read, mode, m)
        check = compare(baseline, run)
        if not check["same_route"]:
            return None, False
        return run[2]["overhead_ms"], all(v for k, v in check.items() if k.startswith("same_"))
    except (StopIteration, ValueError):
        return None, False


def pair(n, mode, m, rep, first):
    grid = scan.ScanGrid(scan.k20_shape(n, mode), (0, 1), (0, 1))
    reader, _ = scan.make_reader(grid, n, mode, settings=scan.antenna_settings())
    measurements_by_type = {}
    for with_meter in (first, not first):
        measurements_by_type[with_meter] = timed_run(grid, reader, mode, m, with_meter)
    base, detail = measurements_by_type[False], measurements_by_type[True]
    identity = keys(n, mode, m, rep)
    r, _, stats, meter, calls = detail
    stage = stage_rows(identity, r, meter, calls)
    costs = sum(meter.ns.values(), Counter())
    totals = elapsed(costs)
    measured = measurements(r)
    base_info = measurements(base[0])
    baseline = base[2]
    if abs(stats["wall_ms"]-sum(costs.values())/MS) > 1e-7 or stats["reader_ms"] != totals["reader_ms"]:
        raise RuntimeError("Stage and wall totals differ.")
    profiled_ms = stats["wall_ms"]-totals["reader_ms"]
    row = dict(**identity, **base_info, first="profile" if first else "plain",
               **{"plain_"+key: val for key, val in baseline.items()},
               profile_wall_ms=stats["wall_ms"], profile_overhead_ms=profiled_ms,
               profile_measured=measured["measured"], profile_route=measured["route_sha256"],
               profile_stages=measured["stages"], **compare(base, detail), **totals)
    if rep == 1:
        replay_ms, match = replay(grid, base, mode, m)
        # Score the accelerated output once, after all timers have stopped.
        y, x = [np.linspace(0., 1., size) for size in base[1].shape]
        truth = reader(*np.meshgrid(x, y))
        row.update(replay_ms=replay_ms, replay_match=int(match),
                   target_nrmse_pct=100*scan._relative_error(base[1], truth))
    else:
        row.update(replay_ms=None, replay_match=None, target_nrmse_pct=None)
    return row, stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--cases", type=int, nargs="+", choices=scan.BENCHMARK_IDS, default=scan.BENCHMARK_IDS)
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2 or len(set(args.cases)) != len(args.cases):
        parser.error("Use unique cases and a positive even number of rounds.")
    require_new(args.out, "core_trials.csv", "stage_trials.csv")
    environment(args.out, "core")
    for job in conditions(args.cases):
        pair(*job, 0, False)
    for rep in range(1, args.rounds+1):
        jobs = conditions(args.cases)
        random.Random(3127 + rep).shuffle(jobs)
        for n, mode, m in jobs:
            row, stages = pair(n, mode, m, rep, bool((rep+n+m+int(mode=="real")) % 2))
            add_rows(args.out/"core_trials.csv", [row])
            add_rows(args.out/"stage_trials.csv", stages)
            print(f"{rep} {n:2} {mode:7} {m} {row['plain_overhead_ms']:9.3f} ms "
                  f"route={row['same_route']} output={row['same_output']}", flush=True)


if __name__ == "__main__":
    main()
