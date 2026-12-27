"""Convert real-latency scans into empirical processing-share thresholds (no extrapolation)."""

import argparse
import bisect
import csv
import json
from collections import defaultdict
from pathlib import Path

MODES = ("real", "complex")
MODELS = ("Multi-KNN", "Multi-RBF")
SCOPES = ("core", "full")
TARGETS = (1, 3)


def key(row):
    return (int(row["case"]), row["mode"], row["model"], row["scope"])


def ident(a):
    return dict(zip(["case", "mode", "model", "scope"], a))


def write_csv(path, rows):
    if not rows:
        return

    def fmt(v):
        return round(v, 10) if isinstance(v, float) else v

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load(folder, baseline, partial=False):
    raw, batches, lookup = [], [], defaultdict(list)
    for sc in SCOPES:
        for r in read_csv(baseline / (sc + "_trials.csv")):
            lookup[key(dict(**r, scope=sc))].append(r)
    summaries = {(int(q["case"]), q["mode"], q["model"]): q for q in read_csv(baseline / "summary.csv")}
    for f in sorted(folder.glob("*-r*.json")):
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError:
            if partial:
                continue
            raise
        if "overhead_ms" not in r:
            continue
        idx = key(r)
        files = lookup[idx]
        assert files
        sc = idx[-1]
        base = summaries[idx[:3]]
        W, A, M, N = r["wall_ms"], r["reader_ms"], r["measured"], r["n10"]
        C = W - A
        mode = r.get("wait_mode", "batch")
        assert W > A > 0 and abs(r["overhead_ms"] - C) < 1e-5
        assert sum(v[0] for v in r["batch_ns"]) == M
        assert len(r["batch_ns"]) == r["batches"]
        assert abs(100 * C / W - r["share_pct"]) < 1e-7
        assert abs(C - r["overhead_ms"]) < 1e-6
        assert abs(r["sleep_ms"] + r["eval_ms"] + r["reader_residual_ms"] - A) < 1e-5
        assert abs(A / M - r["reader_per_point_ms"]) < 1e-7
        assert r["same_counts"] and r["same_method"] and r["same_stop"]
        assert int(float(base["measured"])) == M and int(float(base["n10"])) == N
        seen = r["route_sha256"] in {b["route_sha256"] for b in files}
        row = dict(
            trial_id=f.stem,
            **ident(idx),
            wait_mode=mode,
            phase=r["phase"],
            label=r["label"],
            repeat=r["repeat"],
            M=M,
            N10=N,
            batch_count=r["batches"],
            stages=r["stages"],
            requested_ms=r["requested_ms"],
            t_ms=A / M,
            share_pct=100 * C / W,
            wall_ms=W,
            acquisition_ms=A,
            processing_ms=C,
            sleep_ms=r["sleep_ms"],
            eval_ms=r["eval_ms"],
            reader_residual_ms=r["reader_residual_ms"],
            cpu_ms=r["cpu_ms"],
            baseline_processing_ms=float(base[sc + "_ms"]),
            same_counts=int(r["same_counts"]),
            same_method_and_stop=int(r["same_method"] and r["same_stop"]),
            known_route=int(seen),
            known_route_either_scope=int(
                any(
                    r["route_sha256"] == past["route_sha256"]
                    for s in SCOPES
                    for past in lookup[idx[:3] + (s,)]
                )
            ),
            route_sha256=r["route_sha256"],
            method=r["method"],
            fmax=r["f_max"],
            start_unix_s=r["start_unix"],
            end_unix_s=r["end_unix"],
        )
        raw.append(row)
        for j, (cnt, a, b, c) in enumerate(r["batch_ns"], 1):
            batches.append(
                dict(
                    trial_id=f.stem,
                    batch=j,
                    M_batch=cnt,
                    requested_ms=cnt * r["requested_ms"],
                    eval_ms=(b - a) / 1e6,
                    sleep_ms=(c - b) / 1e6,
                    elapsed_from_first_reader_ms=(a - r["batch_ns"][0][1]) / 1e6,
                )
            )
    return raw, batches


def pava(seq):
    """Equal-weight nondecreasing regression by pooling adjacent violators."""
    blocks = []
    for v in seq:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] * blocks[-1][1] > blocks[-1][0] * blocks[-2][1]:
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
    return [s / n for s, n in blocks for _ in range(n)]


def boundaries(rows, p):
    """Invert the measured acquisition/processing ratio versus effective acquisition time."""
    series = sorted(rows, key=lambda d: d["t_ms"])
    if len(series) < 2:
        return None
    ratios = [r["acquisition_ms"] / r["processing_ms"] for r in series]
    fitted = pava(ratios)
    goal = (100 - p) / p
    j = bisect.bisect_left(fitted, goal)
    if j == 0 or j == len(series):
        return None
    lo, hi = series[j - 1 : j + 1]
    assert lo["share_pct"] >= p - 1e-9 and hi["share_pct"] <= p + 1e-9
    g = (goal - fitted[j - 1]) / (fitted[j] - fitted[j - 1])
    t_star = lo["t_ms"] + (hi["t_ms"] - lo["t_ms"]) * g
    assert lo["t_ms"] <= t_star <= hi["t_ms"] and 0 <= g <= 1
    nearest = min(series, key=lambda q: abs(q["share_pct"] - p))
    first = min((r for r in series if r["share_pct"] <= p), key=lambda q: q["t_ms"])
    old = goal * lo["baseline_processing_ms"] / lo["M"]
    return dict(
        t_star_ms=t_star,
        lower_t_ms=lo["t_ms"],
        upper_t_ms=hi["t_ms"],
        lower_share_pct=lo["share_pct"],
        upper_share_pct=hi["share_pct"],
        lower_requested_ms=lo["requested_ms"],
        upper_requested_ms=hi["requested_ms"],
        lower_processing_ms=lo["processing_ms"],
        upper_processing_ms=hi["processing_ms"],
        nearest_t_ms=nearest["t_ms"],
        nearest_share_pct=nearest["share_pct"],
        nearest_requested_ms=nearest["requested_ms"],
        first_pass_requested_ms=first["requested_ms"],
        first_pass_t_ms=first["t_ms"],
        first_pass_share_pct=first["share_pct"],
        baseline_t_ms=old,
        change_vs_baseline_pct=100 * (t_star / old - 1),
        interval_width_pct=100 * (hi["t_ms"] - lo["t_ms"]) / t_star,
        pooled=int(any(abs(a - b) > 1e-10 for a, b in zip(ratios, fitted))),
        local_pooled=int(any(abs(ratios[i] - fitted[i]) > 1e-10 for i in (j - 1, j))),
        lower_q_fit=fitted[j - 1],
        upper_q_fit=fitted[j],
        lower_id=lo["trial_id"],
        upper_id=hi["trial_id"],
        nearest_id=nearest["trial_id"],
    )


def by_condition(raw):
    grouped = defaultdict(list)
    for r in raw:
        grouped[key(r)].append(r)
    return grouped


def estimates(raw, wait="batch", partial=False):
    data = by_condition([r for r in raw if r["wait_mode"] == wait])
    out = []
    for idx, seq in sorted(data.items()):
        for p in TARGETS:
            row = boundaries(seq, p)
            if not row:
                if partial:
                    continue
                raise ValueError("No pair of observations bracketing " + str((idx, p)))
            out.append(
                dict(**ident(idx), target_pct=p, M=seq[0]["M"], N10=seq[0]["N10"], runs=len(seq), **row)
            )
    return out


def summarize(raw, folder):
    th = estimates(raw, partial=True)
    t = {(key(r), r["target_pct"]): r for r in th}
    one = {(key(r), r["wait_mode"]): r for r in raw if r["requested_ms"] == 1.0}
    summary, control, missing = [], [], []
    for n in range(1, 13):
        for mode in MODES:
            for model in MODELS:
                row = dict(case=n, mode=mode, model=model)
                for sc in SCOPES:
                    idx = (n, mode, model, sc)
                    sub = [r for r in raw if key(r) == idx and r["wait_mode"] == "batch"]
                    if not sub:
                        continue
                    b = one.get((idx, "batch"))
                    single = one.get((idx, "point"))
                    row.update(M=sub[0]["M"], N10=sub[0]["N10"])
                    if all((idx, p) in t for p in TARGETS):
                        assert t[idx, 1]["t_star_ms"] > t[idx, 3]["t_star_ms"]
                    for p in TARGETS:
                        row[f"{sc}_{p}pct_ms"] = t.get((idx, p), {}).get("t_star_ms", "")
                        if (idx, p) not in t:
                            missing.append(
                                dict(
                                    **ident(idx),
                                    target_pct=p,
                                    min_share_pct=min(r["share_pct"] for r in sub),
                                    max_share_pct=max(r["share_pct"] for r in sub),
                                    min_t_ms=min(r["t_ms"] for r in sub),
                                    max_t_ms=max(r["t_ms"] for r in sub),
                                )
                            )
                    if not b or not single:
                        continue
                    control.append(
                        dict(
                            **ident(idx),
                            M=b["M"],
                            N10=b["N10"],
                            point_t_ms=single["t_ms"],
                            point_share_pct=single["share_pct"],
                            point_overhead_ms=single["processing_ms"],
                            point_wall_ms=single["wall_ms"],
                            batch_t_ms=b["t_ms"],
                            batch_share_pct=b["share_pct"],
                            batch_overhead_ms=b["processing_ms"],
                            batch_wall_ms=b["wall_ms"],
                        )
                    )
                if "M" in row:
                    summary.append(
                        {
                            **row,
                            **{
                                f"{sc}_{p}pct_ms": row.get(f"{sc}_{p}pct_ms", "")
                                for sc in SCOPES
                                for p in TARGETS
                            },
                        }
                    )
    if missing:
        print("Add delays to bracket", len(missing), "targets listed in unbracketed.csv.")
        write_csv(folder / "unbracketed.csv", missing)
    checks = []
    for x in sorted(raw, key=lambda r: (key(r), r["label"])):
        if x["wait_mode"] != "point" or not x["label"].startswith("point") or x["label"][-1] not in "13":
            continue
        p = int(x["label"][-1])
        trial = t.get((key(x), p))
        checks.append(
            dict(
                **ident(key(x)),
                target_pct=p,
                requested_ms=x["requested_ms"],
                point_t_ms=x["t_ms"],
                point_share_pct=x["share_pct"],
                point_processing_ms=x["processing_ms"],
                point_wall_ms=x["wall_ms"],
                batch_t_star_ms=trial["t_star_ms"] if trial else "",
                trial_id=x["trial_id"],
            )
        )
    write_csv(folder / "point_checks.csv", checks)
    write_csv(folder / "summary.csv", summary)
    write_csv(folder / "thresholds.csv", th)
    write_csv(folder / "one_ms.csv", control)
    print(
        len(summary), "case/field/pilot combinations,", len(th), "thresholds,", len(raw), "timed scans."
    )


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("input", type=Path, help="Raw experiment directory or archived trials.csv")
    args.add_argument("out", type=Path, help="New output directory")
    args.add_argument("--baseline", type=Path, help="Original scan_timing/results directory")
    a = args.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    if a.input.is_dir():
        if a.baseline is None:
            args.error("Provide --baseline when reading the individual runs.")
        raw, batches = load(a.input, a.baseline)
        write_csv(a.out / "trials.csv", raw)
        write_csv(a.out / "batches.csv", batches)
    else:
        raw = read_csv(a.input)
        for r in raw:
            for col in ("M", "N10", "case"):
                r[col] = int(r[col])
            for col in (
                "requested_ms",
                "t_ms",
                "share_pct",
                "wall_ms",
                "acquisition_ms",
                "processing_ms",
                "baseline_processing_ms",
            ):
                r[col] = float(r[col])
    summarize(raw, a.out)


if __name__ == "__main__":
    main()
