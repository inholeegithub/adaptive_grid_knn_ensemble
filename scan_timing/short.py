"""Check repeatability of the short (<10 ms) core scans in a separate block."""
import argparse
from common import Path, add_rows, environment, keys, measurements, random, require_new, scan
from core import timed_run
from summarize import group, load, med


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()
    by_job = group(load(args.out, "core_trials"))
    jobs = sorted(k for k, b in by_job.items() if med(b, "plain_overhead_ms") < 10)
    if not jobs:
        print("No core median is below 10 ms.")
        return
    if args.rounds <= 0:
        parser.error("Use a positive number of rounds.")
    require_new(args.out, "short_trials.csv")
    environment(args.out, "short")
    for rep in range(-1, args.rounds + 1):
        order = list(jobs)
        random.Random(6301+rep).shuffle(order)
        for n, mode, model in order:
            number = int(n)
            m = {v: k for k, v in scan.MODEL_NAMES.items()}[model]
            grid = scan.ScanGrid(scan.k20_shape(number, mode), (0, 1), (0, 1))
            reader, _ = scan.make_reader(grid, number, mode, settings=scan.antenna_settings())
            run, _, stats, _, _events = timed_run(grid, reader, mode, m)
            if rep > 0:
                add_rows(args.out/"short_trials.csv",
                         [dict(**keys(number, mode, m, rep), **measurements(run), **stats)])
            del run
    print(f"Additional checks for {len(jobs)} configurations, {args.rounds} rounds.")


if __name__ == "__main__":
    main()
