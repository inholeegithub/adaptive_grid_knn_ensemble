"""Check the published measurements offline, or summarize an independent rerun."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np

CONDITIONS = list(product([1, 0], range(1, 13), ["real", "complex"], ["Multi-KNN", "Multi-RBF"]))
VERSIONS = ("original", "revised")
SAVED = Path(__file__).resolve().parents[1]


def outcsv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def readcsv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def trial(row):
    ints = "case order points last nx ny out_nx out_ny rep worker".split()
    floats = "fmax frequency_error_pct ein eout epred unseen avoidance common_output_pct".split()
    for key in ints:
        if key in row:
            row[key] = int(row[key])
    for key in floats:
        row[key] = float(row[key])
    counts = row["stage_counts"]
    row["stage_counts"] = (
        json.loads(counts) if counts.startswith("[") else list(map(int, counts.split()))
    )
    assert row["passed"] in ("True", "False")
    row["passed"] = row["passed"] == "True"
    return row


def gather():
    runs = []
    paths = {}

    def load(path):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = r["path"]
            if key not in paths:
                paths[key] = np.load(path.parent / (key + ".npy"), allow_pickle=False)
            yield r

    for batch in ["primary", "matched", "rest", "extra"]:
        for name in sorted(Path(batch).glob("*/runs.jsonl")):
            runs.extend(load(name))
    fixed = list(load(Path("fixed_obs/pairs.jsonl")))
    return runs, fixed, paths


def validate_route(r, paths):
    data = paths[r["path"]]
    ids, stages = data.T
    assert data.dtype == np.int32 and data.shape == (r["points"], 2)
    assert ids.min() >= 0 and ids.max() < r["nx"] * r["ny"]
    assert np.unique(ids).size == len(ids)
    assert np.all(np.diff(stages) >= 0) and stages[0] == 1 and stages[-1] == r["last"]
    assert list(np.cumsum(np.bincount(stages)[1:])) == r["stage_counts"]
    assert hsh(data) == r["path"] and hsh(np.sort(ids)) == r["mask"]


def key(r):
    return (r["order"], r["case"], r["field"], r["model"], r["version"])


def values(rs, col):
    return [r[col] for r in rs]


def hsh(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:24]


def coord_set(r, paths):
    return set(paths[r["path"]][:, 0])


def mode_row(rs):
    mode = Counter(values(rs, "mask")).most_common(1)[0][0]
    return next(r for r in rs if r["mask"] == mode)


def stats(rs, paths):
    m = mode_row(rs)
    s0 = coord_set(m, paths)
    distinct = {r["mask"]: coord_set(r, paths) for r in {r["path"]: r for r in rs}.values()}
    stats = dict(
        n_median=median(values(rs, "points")),
        n_min=min(values(rs, "points")),
        n_max=max(values(rs, "points")),
        stage=m["last"],
        stop=m["stop"],
        method=m["method"],
        k10_nx=m["out_nx"],
        k10_ny=m["out_ny"],
        frequency=m["fmax"],
        unique_sets=len(distinct),
        unique_stage_routes=len(set(values(rs, "path"))),
        runs_at_mode=values(rs, "mask").count(m["mask"]),
        max_removed_vs_mode=max(len(s0 - p) for p in distinct.values()),
        max_added_vs_mode=max(len(p - s0) for p in distinct.values()),
        strict_passes=sum(values(rs, "passed")),
        mode_mask=m["mask"],
    )
    for name in ["ein", "eout", "common_output_pct", "epred", "unseen"]:
        v = values(rs, name)
        for fn, val in {
            "median": median(v),
            "min": min(v),
            "max": max(v),
            "span": max(v) - min(v),
        }.items():
            tag = name if name.endswith("pct") else name + "_pct"
            stats[tag + "_" + fn] = val
    return stats


def summarize(runs, fixed, paths, repeats):
    groups = defaultdict(list)
    for r in runs:
        groups[key(r)].append(r)
    assert len(groups) == len(CONDITIONS) * 2
    assert set(paths) == {r["path"] for r in runs + fixed}
    assert len(fixed) == 96 and {key(r) for r in fixed} == {
        c + (v,) for c in CONDITIONS if c[0] == 1 for v in VERSIONS
    }
    checked = {}
    for r in runs + fixed:
        route = r["path"]
        metadata = (r["nx"], r["ny"], r["mask"], r["points"], r["last"], r["stage_counts"])
        if route not in checked:
            validate_route(r, paths)
            checked[route] = metadata
        else:
            assert metadata == checked[route], route
    rows = []
    raw = []
    patterns = []
    for k in CONDITIONS:
        a, b = [sorted(groups[k + (v,)], key=lambda r: r["rep"]) for v in VERSIONS]
        assert values(a, "rep") == values(b, "rep") == list(range(1, repeats + 1))
        assert values(a, "worker") == values(b, "worker")
        cfg = dict(scan_order=k[0], case=k[1], field=k[2], model=k[3])
        for rs in [a, b]:
            rep = mode_row(rs)
            for name in ["nx", "ny", "out_nx", "out_ny", "last", "method", "fmax", "stop"]:
                assert len(set(values(rs, name))) == 1, (k, name)
            for m, num in Counter(values(rs, "path")).most_common():
                sample = next(r for r in rs if r["path"] == m)
                v = paths[m]
                ref = coord_set(rep, paths)
                cur = set(v[:, 0])
                patterns.append(
                    dict(
                        **cfg,
                        version=sample["version"],
                        occurrences=num,
                        mask=sample["mask"],
                        route=m,
                        n=len(v),
                        removed_vs_mode=len(ref - cur),
                        added_vs_mode=len(cur - ref),
                        cumulative_counts=" ".join(map(str, sample["stage_counts"])),
                    )
                )
            for r in rs:
                assert np.isfinite([r["ein"], r["eout"], r["fmax"], r["common_output_pct"]]).all()
                assert r["nx"] == a[0]["nx"] and r["ny"] == a[0]["ny"]
                raw.append(dict(r, stage_counts=" ".join(map(str, r["stage_counts"]))))
        old, new = stats(a, paths), stats(b, paths)
        u, v = coord_set(mode_row(a), paths), coord_set(mode_row(b), paths)
        line = dict(
            **cfg,
            input_nx=a[0]["nx"],
            input_ny=a[0]["ny"],
            before_n=old["n_median"],
            after_n=new["n_median"],
            saved=old["n_median"] - new["n_median"],
            before_ein_pct=old["ein_pct_median"],
            after_ein_pct=new["ein_pct_median"],
            before_eout_pct=old["eout_pct_median"],
            after_eout_pct=new["eout_pct_median"],
            eout_change_pp=new["eout_pct_median"] - old["eout_pct_median"],
            after_eout_on_old_grid_pct=new["common_output_pct_median"],
            before_sets=old["unique_sets"],
            after_sets=new["unique_sets"],
            before_matches=old["runs_at_mode"],
            after_matches=new["runs_at_mode"],
            common_points_between_modes=len(u & v),
            original_only=len(u - v),
            revised_only=len(v - u),
        )
        for name in old:
            if name in [
                "n_median",
                "ein_pct_median",
                "eout_pct_median",
                "unique_sets",
                "runs_at_mode",
                "common_output_pct_median",
            ]:
                continue
            line["before_" + name] = old[name]
            line["after_" + name] = new[name]
        rows.append(line)
    print(
        len(rows),
        "comparisons,",
        len(raw),
        "scans,",
        len(fixed),
        "fixed-value scans and",
        len(paths),
        "distinct routes",
    )
    for order in (1, 0):
        subset = [r for r in rows if r["scan_order"] == order]
        for name in ("before", "after"):
            repeated = sum(r[name + "_sets"] == 1 for r in subset)
            points = sum(r[name + "_n"] for r in subset)
            matches = sum(r[name + "_matches"] for r in subset)
            passed = sum(r[name + "_strict_passes"] for r in subset)
            stability = (
                f"{repeated}/48 repeatable, {matches} runs matching the mode"
                if repeats > 1
                else "single pass, repeatability untested"
            )
            print(
                f"order={order} {name} | {stability}, {points:g} readings, {passed} strict passes"
            )
    return rows, raw, patterns


def verify(dest=SAVED, repeats=100):
    runs = [trial(row) for row in readcsv(dest / "trials.csv")]
    fixed = [trial(row) for row in readcsv(dest / "fixed_values.csv")]
    with np.load(dest / "routes.npz", allow_pickle=False) as archive:
        paths = dict(archive)
    rows, _, patterns = summarize(runs, fixed, paths, repeats)
    for filename, calculated in [("comparison.csv", rows), ("routes.csv", patterns)]:
        recorded = readcsv(dest / filename)
        assert len(recorded) == len(calculated)
        for i, (record, row) in enumerate(zip(recorded, calculated)):
            assert record.keys() == row.keys()
            for col, val in row.items():
                ok = (
                    float(record[col]) == val
                    if isinstance(val, (int, float))
                    else record[col] == str(val)
                )
                assert ok, (filename, i + 2, col, record[col], val)
    print("All recorded summary values and route counts match.")


def export(dest, repeats):
    runs, fixed, paths = gather()
    rows, raw, patterns = summarize(runs, fixed, paths, repeats)
    dest.mkdir()
    outcsv(dest / "comparison.csv", rows)
    outcsv(dest / "trials.csv", raw)
    outcsv(dest / "routes.csv", patterns)
    outcsv(dest / "fixed_values.csv", fixed)
    np.savez_compressed(dest / "routes.npz", **paths)
    verify(dest, repeats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="New results directory for a fresh run")
    parser.add_argument("--repeats", default=100, type=int)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled")
    if args.export:
        export(args.export, args.repeats)
    else:
        verify()
