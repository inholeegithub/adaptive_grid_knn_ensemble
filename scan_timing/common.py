"""Shared routines for single-threaded scan benchmarks. Run as a script, not inside a live notebook."""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["MPLBACKEND"] = "Agg"
import csv
import hashlib
import json
import platform
import random
import sys
from collections import Counter
from pathlib import Path
from time import get_clock_info, perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import scipy
import scipy.linalg
from threadpoolctl import threadpool_info

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scan_7stage_retrain as scan

MS = 1_000_000


def check_settings():
    pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
    if not pools or any(p["num_threads"] != 1 or p["internal_api"] != "openblas" for p in pools):
        raise RuntimeError("This experiment requires one OpenBLAS thread for each library.")
    if not (scan.JOINT_CONTROL and scan.JOINT_REUSE and scan.JOINT_CUBIC == "hybrid"
            and scan.JOINT_EARLY_LOCAL and not scan.JOINT_ADAPTIVE_ORDER
            and scan.FMAX_MODE == scan.FMAX_REFIT == 2 and scan.PHASE_CORRECTION == 4):
        raise RuntimeError("Restore the study settings before timing.")
    return pools


def environment(folder, label):
    pools = check_settings()
    folder.mkdir(exist_ok=True, parents=True)
    obj = dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
               scipy=scipy.__version__, blas=[{k: p.get(k) for k in ("internal_api", "version",
               "num_threads", "architecture")} for p in pools], clock=vars(get_clock_info("perf_counter")),
               scan_sha256=hashlib.sha256(Path(scan.__file__).read_bytes()).hexdigest(),
               early_local=scan.JOINT_EARLY_LOCAL, adaptive_order=scan.JOINT_ADAPTIVE_ORDER,
               cubic_backend=scan.JOINT_CUBIC, joint_reuse=scan.JOINT_REUSE, options=sys.argv[1:])
    print(label, obj["platform"], obj["blas"], flush=True)
    (folder / (label + "_environment.json")).write_text(json.dumps(obj, indent=2) + "\n")


def conditions(cases):
    return [(n, mode, m) for n in cases for mode in scan.BENCHMARK_MODES for m in scan.BENCHMARK_MODELS]


def keys(n, mode, model, rep):
    return dict(case=n, mode=mode, model=scan.MODEL_NAMES[model], repeat=rep)


def digest(run):
    h = hashlib.sha256()
    for key in ("coords", "stages"):
        h.update(np.ascontiguousarray(run[key], dtype="<i8").view(np.uint8))
    return h.hexdigest()


def measurements(run):
    size = run["grid"].shape
    n = int(run["n_measured"])
    hist = run["history"]
    if not (n == int(run["mask"].sum()) == sum(h["new_measured"] for h in hist)
            and n == len(np.unique(run["coords"], axis=0)) and run["joint_reuse"]
            and run["early_local"] and not run["adaptive_order"]):
        raise RuntimeError("Invalid scan counts or unexpected joint scan settings.")
    f = run["f_max"]
    n5 = scan.uniform_grid_stats(f, n, *run["grid"].lengths, k=5)["total"]
    return dict(input_ny=size[0], input_nx=size[1], n5=n5, n10=run["grid_k10"]["total"],
                measured=n, stages=len(hist), stop=run["stop_reason"], f_max=f,
                early_local=run["early_local"], adaptive_order=run["adaptive_order"],
                method=run["joint_method"], route_sha256=digest(run))


def add_rows(file, rows):
    with file.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        if f.tell() == 0:
            w.writeheader()
        w.writerows(rows)


def require_new(folder, *names):
    for name in names:
        if (folder / name).exists():
            raise FileExistsError(f"{folder / name} already exists. Choose an empty output directory.")
