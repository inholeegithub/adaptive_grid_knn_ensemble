"""Combine equivalent scan branches and compare all candidates without averaging away failures."""

import os, sys, csv, itertools, json, statistics, math
from pathlib import Path

OUT = Path(os.environ.get("SCAN_OUTPUT", Path(__file__).resolve().parent / "run"))
BASE = (0.9, 0.45, 0.15, 30.0)
KEYS = list(itertools.product(range(1, 13), ("real", "complex"), ("Multi-KNN", "Multi-RBF")))
AFFECTED = [k for k in KEYS if k[0] in (2, 5)]
SEPARATE = [k for k in AFFECTED if k[:2] == (2, "complex")]
VARIABLE = [k for k in AFFECTED if k not in SEPARATE]
PARAMS = ["tau", "a", "gain", "scale"]
METRICS = ["target_pct", "fixed_pct", "input_pct"]
SOURCES = ["pilot", "axes", "joint", "fine", "detail", "neighbours"]


def read(tag):
    with open(OUT / (tag + ".csv"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(r):
    return (int(r["case"]), r["field"], r["model"])


def params(r):
    return tuple(float(r[p]) for p in PARAMS)


def fmtkey(k):
    return f"{k[0]}_{k[1]}_{k[2]}"


def base(tag="baseline"):
    d = {key(r): r for r in read(tag)}
    assert set(d) == set(KEYS)
    return d


def pts(d, ks=KEYS):
    return sum(int(d[k]["points"]) for k in ks)


def error(r):
    return max(float(r[x]) for x in METRICS)


def converged(r):
    return r["stop"] in ("confirmed", "stable")


def stats(d):
    assert len(d) == 48
    n = pts(d)
    worst = max(d, key=lambda k: error(d[k]))
    s = dict(
        points=n,
        pass_output=sum(float(r["target_pct"]) <= 1 for r in d.values()),
        pass_all=sum(error(r) <= 1 for r in d.values()),
        strict=sum(r["strict"] == "True" for r in d.values()),
        converged=sum(converged(r) for r in d.values()),
        worst_max_pct=error(d[worst]),
        worst_scan=fmtkey(worst),
        **{"max_" + p: max(float(r[p]) for r in d.values()) for p in METRICS + ["f_error_pct", "unseen_pct"]},
        mean_target_pct=statistics.mean(float(r["target_pct"]) for r in d.values()),
        failed="|".join(fmtkey(k) for k in KEYS if error(d[k]) > 1),
        **{
            f"case_{i}_{m}": pts(d, [k for k in KEYS if k[:2] == (i, m)])
            for i in [2, 5]
            for m in ["real", "complex"]
        },
    )
    return s


def collect(allow_partial=False):
    baseline = base()
    common = {k: v for k, v in baseline.items() if k not in AFFECTED}
    assert all(r["branch"] in ("cross", "local45") for r in common.values())
    assert all(baseline[k]["branch"] == "local41" for k in VARIABLE)
    assert all(baseline[k]["branch"] == "local21" for k in SEPARATE)
    by_tau = {}
    configs = {}
    labels = {}
    for tag in SOURCES:
        if not (OUT / (tag + ".csv")).exists():
            continue
        for r in read(tag):
            p = params(r)
            k = key(r)
            if k in SEPARATE:
                by_tau.setdefault(p[0], {})[k] = r
            else:
                assert k in VARIABLE
                configs.setdefault(p, {})[k] = r
                labels.setdefault(p, tag)
    sets = {}
    rows = {}
    for p, var in sorted(configs.items()):
        d = {**common, **var, **by_tau.get(p[0], {})}
        if allow_partial and len(d) != 48:
            continue
        assert set(d) == set(KEYS), p
        s = stats(d)
        changes = [name for name, z, y in zip(PARAMS, BASE, p) if y != z]
        rows[p] = dict(
            **dict(zip(PARAMS, p)),
            source=labels[p],
            axis=",".join(changes) or "baseline",
            **s,
            saved=pts(baseline) - s["points"],
            saving_pct=100 * (1 - s["points"] / pts(baseline)),
        )
        sets[p] = d
    return rows, sets, by_tau


def ranking(s):
    return s["points"], s["worst_max_pct"], s["mean_target_pct"], params(s)


def valid(s):
    return s["pass_all"] == 48


def strict(s):
    return valid(s) and s["strict"] == 48 and s["converged"] == 48


def display(rows, sets, num=12):
    for f in (lambda s: s["pass_output"] == 48, valid, strict):
        ok = sorted((s for s in rows.values() if f(s)), key=ranking)
        print(len(ok), "/", len(rows), [(params(s), s["points"]) for s in ok[:3]])
    for s in sorted((s for s in rows.values() if valid(s)), key=ranking)[:num]:
        p = params(s)
        print(
            p,
            s["points"],
            s["strict"],
            s["converged"],
            round(s["worst_max_pct"], 4),
            round(s["max_f_error_pct"], 4),
            " ".join(
                str(sets[p][k]["points"]) + "@" + str(sets[p][k]["stage"]) + "/" + "%.3f" % error(sets[p][k])
                for k in VARIABLE
            ),
        )


if __name__ == "__main__":
    rows, sets, by_tau = collect(True)
    display(rows, sets, int(sys.argv[1]) if len(sys.argv) > 1 else 12)


def pick(rows, extras=True):
    ordered = sorted(rows.values(), key=ranking)
    good = lambda cond: params(next(s for s in ordered if cond(s)))
    best = good(lambda s: s["pass_output"] == 48)
    verified = good(strict)
    margin = good(lambda s: strict(s) and s["worst_max_pct"] <= rows[BASE]["worst_max_pct"] + 1e-10)
    frequency = good(lambda s: strict(s) and s["max_f_error_pct"] < 1e-10)
    choices = {"baseline": BASE, "selected": best}
    if verified != best:
        choices["verified"] = verified
    if extras:
        choices["unseen"] = good(lambda s: strict(s) and s["max_unseen_pct"] <= 1)
    choices["margin"] = margin
    if extras:
        robust = [
            p
            for p, s in rows.items()
            if strict(s) and all(q in rows and strict(rows[q]) for _, _, q in perturb(p))
        ]
        if robust:
            choices["robust"] = min(robust, key=lambda p: ranking(rows[p]))
    choices["same_band"] = frequency
    return choices


def perturb(p):
    for i, (name, delta) in enumerate(zip(PARAMS, (0.01, 0.005, 0.005, 1))):
        for sign in (-1, 1):
            q = list(p)
            q[i] = round(q[i] + sign * delta, 6)
            yield name, sign * delta, tuple(q)


def write(name, records):
    rows = list(records)
    path = OUT.parent / (name + ".csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compare(baseline, final):
    for k in KEYS:
        r, q = baseline[k], final[k]
        saved = int(r["points"]) - int(q["points"])
        row = dict(
            case=k[0],
            field=k[1],
            model=k[2],
            branch=r["branch"],
            saved=saved,
            saving_pct=100 * saved / int(r["points"]),
            target_change_pp=float(q["target_pct"]) - float(r["target_pct"]),
            same_coordinates=r["coordinate_hash"] == q["coordinate_hash"],
            same_first_3=r["prefix_hash"] == q["prefix_hash"],
        )
        for name in [
            "points",
            "stage",
            "target_pct",
            "fixed_pct",
            "input_pct",
            "unseen_pct",
            "f_max",
            "f_error_pct",
            "target_side",
            "stop",
            "predict_pct",
            "strict",
        ]:
            row["base_" + name] = r[name]
            row["new_" + name] = q[name]
        assert r["fixed_side"] == q["fixed_side"]
        row["fixed_side"] = r["fixed_side"]
        yield row


def verify_pair(tag, reference, actual):
    diffs = []
    for k in KEYS:
        u, v = reference[k], actual[k]
        for x in ["points", "stage", "stop", "strict", "target_side", "fixed_side"]:
            assert u[x] == v[x], (tag, k, x, u[x], v[x])
        for x in METRICS + ["f_error_pct"]:
            diffs.append(abs(float(u[x]) - float(v[x])))
    print(tag, "max NRMSE or frequency difference (pp)", max(diffs))
    assert max(diffs) < 1e-5
    return max(diffs)


def finalize():
    rows, sets, by_tau = collect()
    choices = pick(rows)
    complete = {tag: base(tag) for tag in choices}
    reference = complete["baseline"]
    selected = complete["selected"]
    comparisons = list(compare(reference, selected))
    verification = {}
    assert all(not q["same_coordinates"] and q["same_first_3"] for q in comparisons if key(q) in AFFECTED)
    summaries = []
    grouping = []
    for tag, p in choices.items():
        runs = complete[tag]
        verification[tag] = verify_pair(tag, sets[p], runs)
        assert all(q["same_first_3"] for q in compare(reference, runs) if key(q) in AFFECTED)
        assert all(
            q["saved"] == 0 and q["base_stage"] == q["new_stage"]
            for q in compare(reference, runs)
            if key(q) not in AFFECTED
        )
        histories = read(tag + "_stages")
        assert len({key(q) for q in histories}) == 48
        for k, r in runs.items():
            h = [q for q in histories if key(q) == k]
            assert len(h) == int(r["stage"]) and sum(int(q["new"]) for q in h) == int(r["points"]) == int(
                h[-1]["cumulative"]
            )
        stat = stats(runs)
        summaries.append(
            dict(
                configuration=tag,
                **dict(zip(PARAMS, p)),
                **stat,
                saved=pts(reference) - pts(runs),
                saving_pct=100 * (1 - pts(runs) / pts(reference)),
                matched_band=sum(float(r["f_error_pct"]) < 1e-10 for r in runs.values()),
                matched_grid=sum(r["fixed_side"] == r["target_side"] for r in runs.values()),
                changed_coordinates=sum(not q["same_coordinates"] for q in compare(reference, runs)),
            )
        )
        for m in ["real", "complex", "all"]:
            for model in ["Multi-KNN", "Multi-RBF", "both"]:
                kk = [k for k in KEYS if (m == "all" or k[1] == m) and (model == "both" or k[2] == model)]
                a, z = pts(reference, kk), pts(runs, kk)
                grouping.append(
                    dict(
                        configuration=tag,
                        field=m,
                        model=model,
                        scans=len(kk),
                        base_points=a,
                        points=z,
                        saved=a - z,
                        saving_pct=100 * (1 - z / a),
                        max_target_pct=max(float(runs[k]["target_pct"]) for k in kk),
                        mean_target_pct=statistics.mean(float(runs[k]["target_pct"]) for k in kk),
                        max_input_pct=max(float(runs[k]["input_pct"]) for k in kk),
                    )
                )
    for tag in ["baseline", "selected"]:
        if (OUT / (tag + "_order0.csv")).exists():
            verification[tag + "_order0"] = verify_pair(tag + "_order0", complete[tag], base(tag + "_order0"))
    selected_rows = sets[choices["selected"]]
    data4 = []
    for tag, p in choices.items():
        for k in AFFECTED:
            row = sets[p][k]
            stage = next(h for h in read(tag + "_stages") if key(h) == k and h["stage"] == "4")
            assert int(row["new4"]) + int(stage["checks"]) == int(stage["new"])
            data4.append(
                dict(
                    configuration=tag,
                    **{
                        x: row[x]
                        for x in [
                            "case",
                            "field",
                            "model",
                            "base",
                            "b",
                            "factor",
                            "above",
                            "requested",
                            "new4",
                        ]
                    },
                    reused=int(row["requested"]) - int(row["new4"]),
                    checks=stage["checks"],
                    all_new=stage["new"],
                    cumulative=stage["cumulative"],
                )
            )
    ordered = sorted(rows.values(), key=lambda z: (-z["pass_output"], ranking(z)))
    write("grid", ordered)
    write("one_factor", [r for r in rows.values() if "," not in r["axis"]])
    write("comparison", comparisons)
    write(
        "all_comparisons",
        (
            dict(configuration=tag, **q)
            for tag, runs in complete.items()
            if tag != "baseline"
            for q in compare(reference, runs)
        ),
    )
    write("summary", summaries)
    write("by_group", grouping)
    write("stage4", data4)
    write(
        "alternatives",
        (dict(configuration=tag, **r) for tag, runs in complete.items() for r in runs.values()),
    )
    write(
        "threshold_case2_complex",
        (
            dict(
                tau_pct=t,
                model=r["model"],
                points=r["points"],
                stop=r["stop"],
                stage=r["stage"],
                target_pct=r["target_pct"],
                fixed_pct=r["fixed_pct"],
                input_pct=r["input_pct"],
                frequency_error_pct=r["f_error_pct"],
            )
            for t, d in sorted(by_tau.items())
            for k, r in sorted(d.items())
        ),
    )
    write(
        "neighbourhood",
        (
            dict(configuration=tag, perturbed=x, delta=delta, **rows[q])
            for tag, p in choices.items()
            for x, delta, q in perturb(p)
            if q in rows
        ),
    )
    records = dict(
        configurations=len(rows),
        passed_output=sum(s["pass_output"] == 48 for s in ordered),
        passed_all=sum(valid(s) for s in ordered),
        passed_strict_converged=sum(strict(s) for s in ordered),
        complete_thresholds=len(set(p[0] for p in rows)),
        thresholds_including_case2c_probes=len(by_tau),
        chosen=choices,
        max_abs_differences_pp=verification,
        raw_runs={x: len(read(x)) for x in SOURCES if (OUT / (x + ".csv")).exists()},
    )
    (OUT.parent / "selection.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(records, indent=2, ensure_ascii=False))
    return records
