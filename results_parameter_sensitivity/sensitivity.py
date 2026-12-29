"""Reproduce the local refinement sensitivity analysis with the unmodified scanner."""

import os, sys, time, inspect, json, hashlib, csv, itertools, platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

for k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
os.environ["MPLBACKEND"] = "Agg"
ROOT = Path(os.environ.get("SCAN_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy
from scipy.ndimage import gaussian_filter, zoom
import scan_7stage_retrain as sc
from threadpoolctl import threadpool_info

OUT = Path(os.environ.get("SCAN_OUTPUT", Path(__file__).resolve().parent / "run"))
SRC = inspect.getsource(sc._joint_sample)
BASE = (0.9, 0.45, 0.15, 30)
KEYS = list(itertools.product(range(1, 13), ("real", "complex"), (1, 2)))


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def writecsv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sampler(par):
    """Change exactly two expressions in a private copy of the sampler."""
    if par is None or tuple(par) == BASE:
        return sc._joint_sample
    tau, a, g, b0 = par
    pattern1 = "priority>.009*abs(values).max()"
    pattern2 = "np.clip(.45+.15*(max(bw)/30)**2,.45,.65)"
    if SRC.count(pattern1) != 1 or SRC.count(pattern2) != 1:
        raise ValueError("Review the quota expressions for this scanner version")
    text = SRC.replace(pattern1, "priority>tau*abs(values).max()").replace(
        pattern2, "np.clip(a0+gain*(max(bw)/scale)**2,a0,.65)"
    )
    env = dict(vars(sc), tau=tau / 100, a0=a, gain=g, scale=b0)
    exec(compile(text, "<sensitivity>", "exec"), env)
    return env["_joint_sample"]


def profile(grid, z):
    bw = []
    for axis, n in enumerate(grid.shape):
        u = sc._nodes(n, max(33, 2 * int(np.ceil(n / 20)) + 1))
        rc = np.tile(grid.intervals // 2, (len(u), 1))
        rc[:, axis] = u
        vec = z[tuple(rc.T)]
        assert np.all(np.isfinite(vec))
        bw.append(int(sc._line_features(vec)[0]))
    return bw[::-1]


def acquire_scan(key, par=BASE, order=1, runner=None):
    n, m, j = key
    grid = sc.input_grid(n, m)
    reader, _ = sc.make_reader(grid, n, m, settings=sc.antenna_settings())

    def acquire(stage, rc):
        return reader(*grid.xy(rc).T)

    run = sampler(par) if runner is None else runner
    scan = run(grid, m, acquire, j, 4, sc.RBF_MEMBERS, 0.99, order, "all", None, None, 2048)
    assert (
        len(scan["coords"])
        == scan["n_measured"]
        == np.count_nonzero(scan["mask"])
        == len(np.unique(scan["coords"], axis=0))
    )
    return scan, reader


def validate(scan, reader):
    """Evaluate only after acquisition, including a reference-derived output grid."""
    grid = scan["grid"]
    truth = sc._fill_reference(scan, reader, independent=True)
    freq = sc.estimate_ground_truth_f_max(truth, *grid.lengths)
    spec = scan["grid_k10"]
    target = grid.output_grid((spec["ny"], spec["nx"]))
    scan.update(
        has_ground_truth=True,
        ground_truth=truth,
        f_max_truth=freq,
        f_max_relative_error_pct=100 * abs(scan["f_max"] / freq - 1),
        prediction_grid_k10=target,
    )
    scan["ground_truth_k10"] = sc._reference_k10(scan, target, reader)[0]
    sc._audit_scan(scan)
    ref = sc.uniform_grid_stats(freq, scan["n_measured"], *grid.lengths, k=10)
    if ref["nx"] == target.nx:
        fixed = scan["audit"]["nrmse_k10"]
    else:
        same = grid.output_grid((ref["ny"], ref["nx"]))
        fixed = sc._relative_error(
            scan["joint_surface"](same.shape), sc._reference_k10(scan, same, reader)[0]
        )
    a = scan["audit"]
    return dict(
        target_side=target.nx,
        fixed_side=ref["nx"],
        input_pct=100 * a["nrmse_final"],
        target_pct=100 * a["nrmse_k10"],
        fixed_pct=100 * fixed,
        unseen_pct=100 * a["nrmse_unseen"],
        f_ref=freq,
        f_error_pct=100 * abs(scan["f_max"] / freq - 1),
        strict=bool(a["strict_pass"]),
        avoidance_pct=a["truth_avoidance_pct"],
    )


def row_run(args):
    key, par, order = args
    t = time.perf_counter()
    scan, reader = acquire_scan(key, par, order)
    n, m, j = key
    h = scan["history"]
    final = h[-1]
    grid = scan["grid"]
    b = profile(grid, scan["measured"])
    branch = "cross"
    if len(h) > 2 and h[2]["method"].startswith("local"):
        branch = "local" + str(h[2]["working_shape"][0])
    elif len(h) < 3:
        branch = "pilot"
    elif "spectral" in h[2]["method"]:
        branch = "spectral"
    v = validate(scan, reader)
    row = dict(
        case=n,
        field=m,
        model=sc.MODEL_NAMES[j],
        branch=branch,
        side=grid.nx,
        bx=b[0],
        by=b[1],
        stop=scan["stop_reason"],
        stage=len(h),
        points=scan["n_measured"],
        f_max=scan["f_max"],
        predict_pct=100 * final["check_nrmse"] if final["check_nrmse"] is not None else None,
        **v,
        coordinate_hash=digest(scan["coords"]),
        prefix_hash=digest(scan["coords"][: h[min(2, len(h) - 1)]["cum_measured"]])
    )
    hist = [
        dict(
            case=n,
            field=m,
            model=sc.MODEL_NAMES[j],
            stage=k["stage"],
            method=k["method"],
            work_side=k["working_shape"][0],
            new=k["new_measured"],
            cumulative=k["cum_measured"],
            checks=k["checked"],
            f_max=k["stage_fmax"],
            predict_pct=None if k["check_nrmse"] is None else 100 * k["check_nrmse"],
            frequency_change_pct=None if k["frequency_change"] is None else 100 * k["frequency_change"],
        )
        for k in h
    ]
    return row, hist, round(time.perf_counter() - t, 3)


def full(par, tag, workers=4, order=1):
    t = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        out = list(pool.map(row_run, [(key, par, order) for key in KEYS]))
    rows = [item[0] for item in out]
    assert len(rows) == 48
    writecsv(OUT / (tag + ".csv"), rows)
    writecsv(OUT / (tag + "_stages.csv"), [h for r, hh, sec in out for h in hh])
    print(
        tag,
        par,
        round(time.perf_counter() - t, 2),
        "s",
        sum(r["points"] for r in rows),
        "points, maximum errors",
        *(max(r[k] for r in rows) for k in ["input_pct", "target_pct", "fixed_pct"]),
        "strict",
        sum(r["strict"] for r in rows),
        flush=True
    )
    for row, hh, elapsed in out:
        if row["branch"].startswith("local") or not row["strict"]:
            print(
                row["case"],
                row["field"],
                row["model"],
                row["branch"],
                row["bx"],
                row["by"],
                row["stage"],
                row["stop"],
                row["points"],
                round(row["fixed_pct"], 6),
                elapsed,
                flush=True,
            )
    return rows


def environment():
    return dict(
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        blas=threadpool_info(),
        scan_sha256=hashlib.sha256(Path(sc.__file__).read_bytes()).hexdigest(),
        default=BASE,
        grid=sc.GRID_SHAPE,
        ranges=[sc.X_RANGE, sc.Y_RANGE],
        order=1,
        scaling=sc.REGRESSION_SCALING,
        early_local=sc.JOINT_EARLY_LOCAL,
        adaptive_order=sc.JOINT_ADAPTIVE_ORDER,
        cubic=sc.JOINT_CUBIC,
        reuse=sc.JOINT_REUSE,
        model_names=[sc.MODEL_NAMES[j] for j in [1, 2]],
    )


if __name__ == "__main__" and len(sys.argv) < 2:
    sys.exit("For a complete analysis, run python reproduce.py NEW_OUTPUT_DIRECTORY")
if __name__ == "__main__" and sys.argv[1] == "full":
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "environment.json").write_text(json.dumps(environment(), ensure_ascii=False, indent=2))
    full(tuple(map(float, sys.argv[3:7])) if len(sys.argv) >= 7 else BASE, sys.argv[2])


def readrows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def keyof(r):
    return int(r["case"]), r["field"], 1 if r["model"] == "Multi-KNN" else 2


def limited(key, par):
    """Run all stages and independently reconstruct the Stage 4 quota."""
    t0 = time.perf_counter()
    scan, reader = acquire_scan(key, par)
    h = scan["history"]
    n, m, j = key
    grid = scan["grid"]
    b = profile(grid, scan["measured"])
    v = validate(scan, reader)
    base = h[2]["working_shape"][0]
    stage = h[3]
    side = stage["working_shape"][0]
    ix = sc._nodes(grid.nx, base)
    U = scan["measured"][np.ix_(ix, ix)]
    d = abs(U - gaussian_filter(U, 0.7))
    p = zoom(gaussian_filter(d, 0.65), side / base, order=1)
    p[::2, ::2] = -1.0
    tau, a, g, scale = par
    count = int((p > tau / 100 * abs(U).max()).sum())
    factor = 0.48 if base == 21 else float(np.clip(a + g * (max(b) / scale) ** 2, a, 0.65))
    quota = int(factor * np.clip(count, 360, 1750 if base == 21 else 2500))
    return dict(
        case=n,
        field=m,
        model=sc.MODEL_NAMES[j],
        tau=tau,
        a=a,
        gain=g,
        scale=scale,
        base=base,
        b=max(b),
        factor=factor,
        above=count,
        requested=quota,
        new4=len(stage["batches"][0]),
        stop=scan["stop_reason"],
        stage=len(h),
        points=scan["n_measured"],
        f_max=scan["f_max"],
        predict_pct=100 * h[-1]["check_nrmse"],
        **v,
        seconds=round(time.perf_counter() - t0, 3)
    )


TAUS = [
    0.3,
    0.5,
    0.7,
    0.8,
    0.9,
    1.0,
    1.1,
    1.3,
    1.5,
    1.7,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    7.5,
    10.0,
    15.0,
    20.0,
    30.0,
]
ACTIVE = [key for key in KEYS if key[0] in (2, 5)]


def pairsweep():
    start = time.time()
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(limited, key, (tau, *BASE[1:])) for tau in TAUS for key in ACTIVE]
        res = []
        for job in as_completed(jobs):
            res.append(job.result())
            if len(res) % 8 == 0:
                writecsv(OUT / "pilot.csv", sorted(res, key=lambda x: (x["tau"], keyof(x))))
                print("pilot", len(res), len(jobs), round(time.time() - start, 2), flush=True)


if __name__ == "__main__" and sys.argv[1] == "pilot":
    pairsweep()


def batch(tasks, tag, workers=6):
    t = time.perf_counter()
    dest = OUT / (tag + ".csv")
    tasks = list(dict.fromkeys(tasks))
    print(tag, len(tasks), flush=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs = {pool.submit(limited, key, par): (key, par) for key, par in tasks}
        res = []
        for job in as_completed(jobs):
            res.append(job.result())
            if len(res) % 36 == 0 or len(res) == len(jobs):
                writecsv(dest, sorted(res, key=lambda x: (x["tau"], x["a"], x["gain"], x["scale"], keyof(x))))
                print(tag, len(res), len(jobs), round(time.perf_counter() - t, 2), flush=True)


TAU2C = [t / 100 for t in range(101, 131) if t not in (110, 130)] + [
    0.6,
    0.75,
    0.85,
    0.95,
    1.35,
    1.4,
    1.45,
    1.55,
    1.6,
    1.65,
    1.8,
    1.9,
    2.25,
    2.75,
    3.5,
]
K41 = [key for key in ACTIVE if key[:2] != (2, "complex")]
K21 = [key for key in ACTIVE if key[:2] == (2, "complex")]


def axes_grid():
    return (
        [
            (0.9, a, 0.15, 30)
            for a in [0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.55, 0.6, 0.65]
        ]
        + [
            (0.9, 0.45, g, 30)
            for g in [0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.175, 0.2, 0.25, 0.3, 0.45, 0.6]
        ]
        + [(0.9, 0.45, 0.15, d) for d in [15, 20, 25, 35, 40, 45, 60]]
        + [
            (t, a, 0.0, 30)
            for t in [0.9, 1.1, 1.2]
            for a in (
                0.015,
                0.025,
                0.05,
                0.075,
                0.10,
                0.125,
                0.15,
                0.175,
                0.20,
                0.225,
                0.25,
                0.275,
                0.30,
                0.35,
                0.40,
                0.50,
                0.60,
            )
        ]
    )


if __name__ == "__main__" and sys.argv[1] == "axes":
    batch(
        [(key, (t, *BASE[1:])) for t in TAU2C for key in K21]
        + [(key, par) for par in axes_grid() for key in K41],
        "axes",
    )
TAU_EXTRA = [v / 1000 for v in range(1161, 1190) if v % 10 != 0]


def joint_grid():
    return [
        (t, a, g, 30)
        for t in [0.8, 0.9, 1.0, 1.1, 1.15, 1.17]
        for a in [0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2]
        for g in [0.10, 0.15, 0.20, 0.25, 0.30]
    ]


def form_tasks(params, extra=()):
    """Reuse the 21-node branch by threshold and the 41-node branch by tuple."""
    done = set()
    for tag in ["pilot", "axes", "joint", "fine", "detail", "neighbours"]:
        if not (OUT / (tag + ".csv")).exists():
            continue
        for r in readrows(OUT / (tag + ".csv")):
            done.add((keyof(r), tuple(float(r[k]) for k in ("tau", "a", "gain", "scale"))))
    covered = {(k, v[0]) for k, v in done if k in K21}
    jobs = [
        (k, (t, *BASE[1:]))
        for t in dict.fromkeys(list(extra) + [p[0] for p in params])
        for k in K21
        if (k, t) not in covered
    ]
    jobs.extend((k, v) for v in params for k in K41 if (k, v) not in done)
    return jobs


if __name__ == "__main__" and sys.argv[1] == "joint":
    batch(form_tasks(sorted(joint_grid(), reverse=True), TAU_EXTRA), "joint")


def fine_grid():
    controls = [(v / 100, *BASE[1:]) for v in range(111, 121)]
    controls += [(v / 1000, *BASE[1:]) for v in (1169, 1171, 1172, 1187, 1188)]
    return controls + [
        (t, x / 1000, y / 1000, 30)
        for t in (1.17, 1.16, 1.14, 1.1)
        for x in range(45, 111, 5)
        for y in range(140, 231, 5)
        if 0.261 <= x / 1000 + (31 / 30) ** 2 * y / 1000 <= 0.281
        and x / 1000 + (13 / 30) ** 2 * y / 1000 >= 0.084
    ]


if __name__ == "__main__" and sys.argv[1] == "fine":
    batch(form_tasks(fine_grid()), "fine")


def detail_grid():
    low = [
        (1.17, x / 10000, y / 10000, 30)
        for x in range(300, 476, 25)
        for y in range(2025, 2401, 25)
        if 0.265 <= x / 10000 + (31 / 30) ** 2 * y / 10000 <= 0.282
    ]
    mid = [
        (1.17, x / 10000, y / 10000, 30)
        for x in range(775, 926, 25)
        for y in range(1625, 1926, 25)
        if 0.267 <= x / 10000 + (31 / 30) ** 2 * y / 10000 <= 0.283
        and x / 10000 + (13 / 30) ** 2 * y / 10000 >= 0.114
    ]
    side = [
        (t, a, g, 30)
        for t in (1.15, 1.165, 1.169, 1.171)
        for a, g in (
            (0.04, 0.215),
            (0.0425, 0.2125),
            (0.045, 0.21),
            (0.05, 0.205),
            (0.0825, 0.175),
            (0.085, 0.1725),
            (0.085, 0.18),
            (0.09, 0.17),
        )
    ]
    exact = [
        (t, a, g, 30)
        for t in (1.10, 1.17)
        for a in (0.125, 0.14, 0.15, 0.16, 0.175)
        for g in (0.28, 0.30, 0.32, 0.34)
    ]
    axis = [(0.9, v / 1000, 0.15, 30) for v in range(80, 100, 5)]
    return low + mid + side + exact + axis


if __name__ == "__main__" and sys.argv[1] == "detail":
    batch(form_tasks(detail_grid()), "detail")


def neighbours_grid():
    from aggregate import collect, pick, perturb

    rows, _, _ = collect()
    anchors = list(pick(rows, extras=False).values()) + [(1.15, 0.085, 0.19, 30)]
    return list(dict.fromkeys(anchors + [q for p in anchors for _, _, q in perturb(p)]))


if __name__ == "__main__" and sys.argv[1] == "neighbours":
    batch(form_tasks(neighbours_grid()), "neighbours")


def verify():
    from aggregate import collect, pick, finalize

    rows, _, _ = collect()
    choices = pick(rows)
    print("Full confirmation", choices, flush=True)
    for tag, p in choices.items():
        if tag != "baseline":
            full(p, tag)
    for tag in ["baseline", "selected"]:
        full(choices[tag], tag + "_order0", order=0)
    finalize()


if __name__ == "__main__" and sys.argv[1] == "verify":
    verify()
