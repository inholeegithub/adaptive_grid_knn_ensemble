"""Run the existing Scan Only benchmark with real delays from a fixed schedule."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import importlib.util
import inspect
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import sys
import time
from unittest.mock import patch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return int(row["case"]), row["mode"], row["model"]


def identity(job):
    return f"{job['phase']}-{int(job['case']):02d}-{job['mode']}-{job['model']}-{job['label']}-{job['rep']}"


def save_batch_times(batches, start, stop):
    global stamps
    stamps = (start, stop, batches)


def initialize(source, out, ref):
    global bench, timing, scan, references, known_routes, dest, timed_scan, warm
    dest = out
    sys.path.insert(0, str(source.parent))
    import common as timing
    scan = timing.scan
    spec = importlib.util.spec_from_file_location("scan_only", source / "benchmark.py")
    bench = importlib.util.module_from_spec(spec)
    with patch.object(sys, "argv", ["benchmark.py", str(dest), "--source", str(source.parent)]):
        spec.loader.exec_module(bench)
    old = json.loads((ref / "scan_environment.json").read_text())
    timing.check_settings()
    if digest(Path(scan.__file__)) != old["scan_sha256"]:
        raise RuntimeError("Scan Only baseline mismatch")
    references = {key(r): r for r in read(ref / "delay.csv")}
    known_routes = {k: set() for k in references}
    for row in read(ref / "trials.csv") + list(references.values()):
        known_routes[key(row)].add(row["route_sha256"])
    for name in ("_score_scan", "_fill_reference", "_reference_k10", "_joint_detail",
                 "_apply_probe_refit", "_evaluate_k10", "_audit_scan", "_component_scores",
                 "estimate_ground_truth_f_max"):
        setattr(scan, name, bench.forbidden)
    bench.sample, bench.stamps = bench.controller()
    code = inspect.getsource(bench.adaptive)
    anchor = "    return row, spec"
    if code.count(anchor) != 1:
        raise RuntimeError("Check the timing helper before inserting the batch audit")
    ns = dict(vars(bench), save_batch_times=save_batch_times)
    exec(compile(code.replace(anchor, "    save_batch_times(batches, start, stop)\n" + anchor),
                 "<post-scan-audit>", "exec"), ns)
    timed_scan = ns["adaptive"]
    for mode, m in [("real", 1), ("complex", 2)]:
        timed_scan(7, mode, m, 0, 0)
    warm = False


def execute(job):
    global warm
    if not warm:
        time.sleep(float(job["start_offset_s"]))
        warm = True
    n, mode, name = key(job)
    model = {v: k for k, v in scan.MODEL_NAMES.items()}[name]
    ref = references[n, mode, name]
    d = float(job["request_ms"])
    trial_id = identity(job)
    active = dest / ("progress-" + str(os.getpid()) + ".json")
    start_time = time.time()
    active.write_text(json.dumps(dict(id=trial_id, start=start_time, expected_s=d*int(ref["measured"])/1000)))
    row, _ = timed_scan(n, mode, model, int(job["rep"]), d)
    end_time = time.time()
    s, e, batches = stamps
    for col in ("measured", "n10", "stages", "method", "stop", "batches", "input_nx", "input_ny"):
        if str(row[col]) != ref[col]:
            raise RuntimeError(f"{trial_id} has a different {col}: {row[col]} vs {ref[col]}")
    if float(ref["f_max"]) != row["f_max"] or not d > 0:
        raise RuntimeError("Bandwidth or delay mismatch")
    if (e - s != round(row["scan_wall_ms"] * 1e6)
            or sum(c-a for num, a, b, c in batches) != round(row["acquisition_ms"]*1e6)
            or any(c-b < round(d*num*1e6)-1000 for num,a,b,c in batches)):
        raise RuntimeError("Clock accounting failed")
    info = dict(id=trial_id, phase=job["phase"], label=job["label"], pid=os.getpid(),
                known_route=int(row["route_sha256"] in known_routes[n, mode, name]),
                start_unix=start_time, end_unix=end_time, start_ns=s, stop_ns=e,
                **row, batch_log=batches)
    with (dest / (trial_id + ".json")).open("x") as fp:
        json.dump(info, fp)
    active.write_text("{}")
    return trial_id, row["share_pct"]


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--baseline", type=Path, help="Directory of the Scan Only results for this study.")
    args = p.parse_args()
    args.source = args.source.resolve()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = read(args.plan)
    if len(set(identity(job) for job in jobs)) != len(jobs):
        raise ValueError("Trial identifiers must be unique")
    jobs = [j for j in jobs if not (args.out / (identity(j)+".json")).exists()]
    if not jobs:
        return
    src = args.source
    baseline = (args.baseline or src / "results").resolve()
    clock = time.time()
    env = dict(platform=platform.platform(), python=platform.python_version(), cores=os.cpu_count(),
               workers=args.workers, plan=args.plan.name, plan_sha256=digest(args.plan),
               driver_sha256=digest(Path(__file__)), benchmark_sha256=digest(src/"benchmark.py"),
               baseline_summary_sha256=digest(baseline/"summary.csv"),
               reference_env=json.loads((baseline/"scan_environment.json").read_text()),
               started=clock, jobs=len(jobs))
    envfile = args.out / f"env-{args.plan.stem}-{int(clock)}.json"
    envfile.write_text(json.dumps(env, indent=2))
    print(f"Starting {len(jobs)} runs with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=initialize, initargs=(src,args.out,baseline)) as pool:
        futures = [pool.submit(execute, j) for j in jobs]
        for ix, fut in enumerate(as_completed(futures),1):
            tid, share = fut.result()
            if ix % 24 == 0 or ix == len(jobs):
                print(f"{ix}/{len(jobs)}, {time.time()-clock:.1f} s, latest {tid}, {share:.3f}%", flush=True)
    env["ended"] = time.time()
    envfile.write_text(json.dumps(env, indent=2))


if __name__ == "__main__":
    run()
