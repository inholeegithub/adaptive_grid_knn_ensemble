"""Time the measurement-only application, including raw maps and the requested refit."""
import argparse
from contextlib import ExitStack
from functools import wraps
from time import process_time_ns

from common import (MS, Counter, Path, add_rows, conditions, environment, keys,
                    measurements, now, np, patch, random, require_new, scan)


def run_full(n, mode, m, rep):
    elapsed, calls = Counter(), Counter()
    num_read = 0

    def timed(label, fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            start = now()
            result = fn(*args, **kwargs)
            elapsed[label] += now() - start
            calls[label] += 1
            return result
        return wrapper

    maker = scan.make_reader

    def make(*args, **kwargs):
        reader, info = maker(*args, **kwargs)

        def read(x, y):
            nonlocal num_read
            t = now()
            val = reader(x, y)
            elapsed["reader"] += now() - t
            calls["reader"] += 1
            num_read += x.size
            return val
        return read, info

    with ExitStack() as stack:
        stack.enter_context(patch.object(scan, "make_reader", make))
        for name in ("_joint_sample", "_joint_detail", "_apply_probe_refit", "_evaluate_k10",
                     "_audit_scan", "compute_4th_derivative_score", "compute_local_fft_hf_score"):
            stack.enter_context(patch.object(scan, name, timed(name, getattr(scan, name))))
        cpu = process_time_ns()
        t = now()
        result = scan.run_configured(option=n, scan_mode=2, shape="k20", value_type=mode,
                                     regression_model=m, function_modes={}, functions={},
                                     compare_refit=False, verbose=False, compute_k10=True,
                                     stage_csv_path=None, csv_path=None, refit_csv_path=None, data_dir=None)
        total = now() - t
        cpu = process_time_ns() - cpu
    [(actual, center, policy, model, number, r)] = scan.iter_scans(result["experiments"])
    d4, local = "compute_4th_derivative_score", "compute_local_fft_hf_score"
    if ((actual, center, policy, model, number) != (2, 2, 2, m, n) or r["has_ground_truth"]
            or r["n_measured"] != num_read or calls["_joint_sample"] != 1
            or calls[d4] != 1 or calls[local] or not r["refit_kind"]):
        raise RuntimeError("Unexpected acquisition or diagnostic path.")
    # Internal fit times accumulate both the pilot and the full map fit. Keep detail
    # setup and the full map fit together. Deduct only the raw prediction and D4.
    pred = round(r["timing"]["predict"] * 1e9)
    refit_pred = round(r["refit_map_s"] * 1e9)
    parts = dict(joint=elapsed["_joint_sample"] - elapsed["reader"], d4=elapsed[d4],
                 detail_map=pred, detail_fit_setup=elapsed["_joint_detail"] - pred - elapsed[d4],
                 refit_map=refit_pred, refit_fit_setup=elapsed["_apply_probe_refit"] - refit_pred,
                 ensemble_k10=elapsed["_evaluate_k10"], joint_output_audit=elapsed["_audit_scan"])
    overhead = total - elapsed["reader"]
    parts["other"] = overhead - sum(parts.values())
    if min(parts.values()) < 0 or sum(parts.values()) != overhead:
        raise RuntimeError("Overlapping application timers.")
    return dict(**keys(n, mode, m, rep), **measurements(r), batches=calls["reader"],
                d4_calls=calls[d4], local_fft_calls=calls[local], refit_kind=r["refit_kind"],
                wall_ms=total/MS, cpu_ms=cpu/MS, reader_ms=elapsed["reader"]/MS,
                overhead_ms=overhead/MS, **{k + "_ms": v/MS for k, v in parts.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--cases", type=int, nargs="+", choices=scan.BENCHMARK_IDS, default=scan.BENCHMARK_IDS)
    args = p.parse_args()
    if args.rounds < 1 or len(set(args.cases)) != len(args.cases):
        p.error("Use unique cases and a positive number of rounds.")
    require_new(args.out, "full_trials.csv")
    environment(args.out, "full")
    for mode, model in (("real", 1), ("complex", 2)):
        run_full(7, mode, model, 0)
    for rep in range(1, args.rounds + 1):
        schedule = conditions(args.cases)
        random.Random(2801 + rep).shuffle(schedule)
        for i, (n, mode, m) in enumerate(schedule, 1):
            row = run_full(n, mode, m, rep)
            add_rows(args.out / "full_trials.csv", [row])
            print(f"{rep} {i:2}/{len(schedule)}  {n:2} {mode:7} {m}  {row['overhead_ms']:.2f} ms", flush=True)


if __name__ == "__main__":
    main()
