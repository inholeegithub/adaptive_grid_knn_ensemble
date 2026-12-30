"""Repeat independent sensor queries. The reference grids are loaded only for post-scan scoring."""

from pathlib import Path
import hashlib, importlib, itertools, sys, time, json
from functools import lru_cache
import numpy as np
from threadpoolctl import threadpool_info
from pilot import scan


@lru_cache(None)
def refs(n, field):
    stem = "refs/%02d_%s" % (n, field)
    return (
        np.load(stem + "_input.npy", mmap_mode="r"),
        np.load(stem + "_out.npy", mmap_mode="r"),
        float(Path(stem + "_freq").read_text()),
    )


@lru_cache(None)
def other_target(m, n, field, shape):
    grid = m.input_grid(n, field)
    read = m.make_reader(grid, n, field, settings=m.antenna_settings())[0]
    a = refs(n, field)[0]
    data = dict(grid=grid, mask=np.zeros(grid.shape, bool), ground_truth=a)
    return m._reference_k10(data, grid.output_grid(shape), read)[0]


def sig(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:24]


def evaluation(m, sc, n, field, model, order, dest):
    pos = sc["coords"]
    g = sc["grid"]
    spec = sc["grid_k10"]
    grid2 = g.output_grid((spec["ny"], spec["nx"]))
    ids = np.ravel_multi_index(pos.T, g.shape)
    assert (
        np.unique(ids).size
        == sc["n_measured"]
        == pos.shape[0]
        == int(sc["mask"].sum())
        == len(sc["stages"])
    )
    assert np.array_equal(np.sort(ids), np.flatnonzero(sc["mask"]))
    assert np.array_equal(pos, np.vstack([h["new_coords"] for h in sc["history"]]))
    picked = ids.astype(np.int32)
    path = np.column_stack([picked, sc["stages"]]).astype(np.int32)
    mh = sig(np.sort(picked))
    ph = sig(path)
    coords_file = dest / f"{ph}.npy"
    if not coords_file.exists():
        np.save(coords_file, path)
    a, b, f = refs(n, field)
    assert a.shape == g.shape
    common = b
    if b.shape != grid2.shape:
        b = other_target(m, n, field, grid2.shape)
    sc.update(
        has_ground_truth=True,
        ground_truth=a,
        f_max_truth=f,
        ground_truth_k10=b,
        f_max_relative_error_pct=100 * abs(sc["f_max"] / f - 1),
        prediction_grid_k10=grid2,
    )
    m._audit_scan(sc)
    z = sc["audit"]
    common_error = 100 * (
        z["nrmse_k10"]
        if common.shape == b.shape
        else m._relative_error(sc["joint_surface"](common.shape), common)
    )
    return dict(
        common_output_pct=common_error,
        case=n,
        field=field,
        model=m.MODEL_NAMES[model],
        order=order,
        points=len(path),
        last=len(sc["history"]),
        stop=sc["stop_reason"],
        method=sc["joint_method"],
        nx=g.nx,
        ny=g.ny,
        out_nx=grid2.nx,
        out_ny=grid2.ny,
        mask=mh,
        path=ph,
        fmax=sc["f_max"],
        frequency_error_pct=sc["f_max_relative_error_pct"],
        ein=100 * z["nrmse_final"],
        eout=100 * z["nrmse_k10"],
        epred=100 * sc["history"][-1]["check_nrmse"],
        unseen=100 * z["nrmse_unseen"],
        avoidance=100 * sc["avoidance_ratio"],
        passed=z["strict_pass"],
        stage_counts=[h["cum_measured"] for h in sc["history"]],
    )


def main(version, group, workers, first, last, subset, outdir):
    if version not in ("original", "revised"):
        raise ValueError("Choose original or revised")
    m = importlib.import_module(version)
    assert all(x["num_threads"] == 1 for x in threadpool_info() if x["user_api"] == "blas")
    dest = Path(outdir) / f"{version}_{group}"
    dest.mkdir(exist_ok=True, parents=True)
    tests = {"all": range(1, 13), "antenna": range(6, 13), "other": [1, 2, 3, 4, 5]}[subset]
    combos = list(itertools.product(tests, ["real", "complex"], [1, 2], [0, 1]))
    start = time.perf_counter()
    with (dest / "runs.jsonl").open("w") as fp:
        # Rotate the case order across repetitions, using the same schedule for both versions.
        for rep in range(first + group, last + 1, workers):
            shift = (rep * 19) % len(combos)
            sequence = combos[shift:] + combos[:shift]
            if rep % 2 == 0:
                sequence = sequence[::-1]
            for n, field, model, order in sequence:
                sc = scan(m, n, field, model, order)
                entry = evaluation(m, sc, n, field, model, order, dest)
                entry.update(version=version, rep=rep, worker=group)
                print(json.dumps(entry), file=fp, flush=True)
                del sc
            print(version, group, rep, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    v, w, k, a, b, sub, d = sys.argv[1:]
    main(v, int(w), int(k), int(a), int(b), sub, d)
