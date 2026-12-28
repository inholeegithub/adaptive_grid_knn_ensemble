"""Isolate the original stage-2 selector using its actual stage-1 inputs."""
import argparse
from contextlib import ExitStack

from common import (MS, Counter, Path, add_rows, conditions, environment, keys,
                    now, np, patch, random, require_new, scan)


class StopAfterSelection(Exception):
    pass


def measure(n, mode, m, rounds):
    grid = scan.input_grid(n, mode)
    reader, _ = scan.make_reader(grid, n, mode, settings=scan.antenna_settings())
    original = scan.select_adaptive_candidates
    rows = []

    def acquire(stage, rc):
        if stage != 1:
            raise RuntimeError("Only the initial measurements should be needed.")
        return reader(*grid.xy(rc).T)

    def capture(*args, **kwargs):
        if args[4] != 2:
            raise RuntimeError("Expected the first adaptive selection at stage 2.")
        trial = Counter()

        def clock(name, fn):
            def wrapped(*a, **kw):
                t = now()
                result = fn(*a, **kw)
                trial[name] += now()-t
                trial[name+"_calls"] += 1
                return result
            return wrapped

        with ExitStack() as stack:
            for k, name in (("compute_4th_derivative_score", "d4"), ("compute_local_fft_hf_score", "local")):
                stack.enter_context(patch.object(scan, k, clock(name, getattr(scan, k))))
            for rep in range(rounds+1):
                trial.clear()
                t = now()
                rc, stats = original(*args, **kwargs)
                wall = now()-t
                if trial["d4_calls"] != 1 or trial["local_calls"] != 1:
                    raise RuntimeError("Selector calls changed.")
                if rep == 0:
                    reference = rc.copy()
                else:
                    if not np.array_equal(reference, rc):
                        raise RuntimeError("Candidate coordinates changed on the same inputs.")
                    rest = wall - trial["d4"] - trial["local"]
                    if rest < 0:
                        raise RuntimeError("Overlapping timers.")
                    rows.append(dict(**keys(n, mode, m, rep), stage=2, side=grid.nx, input_ny=grid.ny, input_nx=grid.nx,
                                     base_stride=args[5], pilot=int(args[3].sum()),
                                     candidates=stats["n_candidates"], selected=len(rc),
                                     d4_ms=trial["d4"]/MS, local_fft_score_ms=trial["local"]/MS,
                                     select_rest_ms=rest/MS, selector_ms=wall/MS))
                del stats, rc
        raise StopAfterSelection

    with patch.object(scan, "select_adaptive_candidates", capture):
        try:
            scan.run_adaptive_stages(grid, mode, None, "auto", acquire, budget_control=False,
                                     phase_correction=4, regression_model=m, rbf_configs=scan.RBF_MEMBERS,
                                     center_check=True, center_mode=2, threshold_policy=2, rbf_pilot_tuning=True)
        except StopAfterSelection:
            return rows
    raise RuntimeError("The original selector was not reached.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cases", type=int, nargs="+", choices=scan.BENCHMARK_IDS, default=scan.BENCHMARK_IDS)
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.cases)) != len(args.cases):
        parser.error("Use unique cases and a positive number of rounds.")
    require_new(args.out, "selector_trials.csv")
    environment(args.out, "selector")
    jobs = conditions(args.cases)
    random.Random(2749).shuffle(jobs)
    for n, mode, m in jobs:
        rows = measure(n, mode, m, args.rounds)
        add_rows(args.out/"selector_trials.csv", rows)
        print(n, mode, m, round(float(np.median([r["selector_ms"] for r in rows])), 3), flush=True)


if __name__ == "__main__":
    main()
