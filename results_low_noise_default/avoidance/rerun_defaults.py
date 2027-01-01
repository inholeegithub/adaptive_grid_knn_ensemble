"""Run the live Joint Scan defaults on the original paired discovery and holdout scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from random import Random
import sys
import time

HERE = Path(__file__).resolve().parent


def prepare(repo):
    global driver
    sys.path.insert(0, str(repo / "results_low_noise_default"))
    import verify_defaults as driver
    driver.setup(False)


def run(item):
    return driver.replay(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python with assertions enabled.")
    repo = args.repo.resolve()
    prepare(repo)
    import rerun
    audit = json.loads((repo/"results_low_noise_default/script_audit.json").read_text())
    assert rerun.digest(repo/"scan_7stage_retrain.py") == audit["controller_sha256"]
    assert driver.CUTOFF == audit["cutoffs"]
    cases = [(kind, model, level) for kind in ("real","complex")
             for level in driver.sim.LEVELS for model in (1,2)]
    jobs = [(name, scene, cases) for name, scenes in rerun.load_fields(repo).items() for scene in scenes]
    assert len(jobs) == 600 and len(cases) == 16
    Random(32516).shuffle(jobs)
    rows = []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare, initargs=(repo,)) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            try:
                rows.extend(future.result())
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
            if i == 1 or i % 40 == 0:
                print(i, "fields", len(rows), "scans", round(time.monotonic()-start, 1), "s", flush=True)
    assert len(rows) == len({r["run_id"] for r in rows}) == 9600
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"default_scans.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["run_id"]))


if __name__ == "__main__":
    main()
