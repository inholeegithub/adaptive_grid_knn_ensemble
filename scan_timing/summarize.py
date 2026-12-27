"""Build summaries and check the time ledgers without running any scans."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np

KEYS = ("case", "mode", "model")
COSTS = ("grid", "priority", "probes", "route", "ingest", "phase", "fit", "predict",
         "profile", "fft1", "fft2", "order", "spectrum", "transfer", "spline", "scattered",
         "cross", "smooth", "reuse", "output", "control")
GROUPS = ("selection", "fft", "interpolation", "ensemble", "spectral_rest", "remaining")
FULL = ("joint", "d4", "detail_map", "detail_fit_setup", "refit_map", "refit_fit_setup",
        "ensemble_k10", "joint_output_audit", "other")


def load(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(folder, name, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 10) if isinstance(v, float) else v for k, v in row.items()})


def group(rows, extra=()):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in KEYS + extra)].append(r)
    return result


def vals(rows, name):
    return [float(r[name]) for r in rows if r[name] != ""]


def med(rows, name):
    return median(vals(rows, name))


def avg(rows, name):
    return fmean(vals(rows, name))


def stats(rows, key, name):
    q1, mid, q3 = np.percentile(vals(rows, key), [25, 50, 75])
    return {name+"_ms": mid, name+"_q1_ms": q1, name+"_q3_ms": q3}


def reconcile(row, total, fields):
    if abs(float(row[total])-sum(float(row[k]) for k in fields)) > 1e-6:
        raise ValueError(f"Unbalanced {total} for {tuple(row[k] for k in KEYS)}.")


def details(rows, tags, prefix=""):
    return {prefix+k+"_ms": avg(rows, k+"_ms") for k in tags}


def annotate(rows, name):
    for r in rows:
        for k in (5, 10):
            uniform = int(r["n"+str(k)])
            n = int(r["measured"])
            r[f"a{k}_pct"] = 100*(uniform-n)/uniform
            if uniform > n:
                r[f"threshold{k}_us"] = 1000*float(r[name])/(uniform-n)
            else:
                r[f"threshold{k}_us"] = ""
        r["cost_per_sample_us"] = 1000*float(r[name])/n
        r["cost_per_input_mp_ms"] = 1e6*float(r[name])/(int(r["input_ny"])*int(r["input_nx"]))


def threshold(rows, k):
    times = vals(rows, f"threshold{k}_us")
    return median(times) if len(times) == len(rows) else None


def make(folder):
    c, f, l, st = (load(folder, k+"_trials") for k in ("core", "full", "selector", "stage"))
    annotate(c, "plain_overhead_ms")
    annotate(f, "overhead_ms")
    for r in f:
        reconcile(r, "wall_ms", ("overhead_ms", "reader_ms"))
        reconcile(r, "overhead_ms", [k+"_ms" for k in FULL])
    for r in l:
        reconcile(r, "selector_ms", ("d4_ms", "local_fft_score_ms", "select_rest_ms"))
    by_run = group(st, ("repeat",))
    for r in c:
        reconcile(r, "plain_wall_ms", ("plain_overhead_ms", "plain_reader_ms"))
        reconcile(r, "plain_overhead_ms", ("plain_first_ms", "plain_gaps_ms", "plain_tail_ms"))
        reconcile(r, "profile_wall_ms", ("profile_overhead_ms", "reader_ms"))
        reconcile(r, "profile_overhead_ms", [k+"_ms" for k in COSTS])
        reconcile(r, "profile_overhead_ms", [k+"_ms" for k in GROUPS])
        stages = by_run[tuple(r[k] for k in KEYS+("repeat",))]
        if (len(stages) != 1 + int(r["profile_stages"])
                or sum(int(h["new_points"]) for h in stages) != int(r["profile_measured"])
                or any(abs(sum(vals(stages, k+"_ms")) - float(r[k+"_ms"])) > 1e-6
                       for k in COSTS + GROUPS + ("reader",))):
            raise ValueError("Incorrect stage breakdown.")
    if len(by_run) != len(c):
        raise ValueError("Missing or unexpected stage records.")
    by_core, by_full, by_select = group(c), group(f), group(l)
    if by_core.keys() != by_full.keys() or by_core.keys() != by_select.keys():
        raise ValueError("The experiments cover different cases.")
    for source in (by_core, by_full, by_select):
        repeats = max(len(batch) for batch in source.values())
        if any(sorted(int(r["repeat"]) for r in batch) != list(range(1, repeats+1))
               for batch in source.values()):
            raise ValueError("Missing or duplicated runs.")
    summary, components, stages = [], [], []
    for key in sorted(by_core, key=lambda k: (int(k[0]), k[1] != "real", k[2])):
        a, b, d = by_core[key], by_full[key], by_select[key]
        tag = dict(zip(KEYS, key))
        r = a[0]
        first = next(z for z in a if z["repeat"] == "1")
        row = dict(**tag, side=r["input_nx"], n5=med(a,"n5"), n10=med(a,"n10"),
                   measured=med(a,"measured"), min_m=min(vals(a,"measured")), max_m=max(vals(a,"measured")),
                   stages=med(a,"stages"), batches=med(a,"plain_batches"),
                   full_measured=med(b,"measured"), full_n5=med(b,"n5"), full_n10=med(b,"n10"),
                   a5_pct=med(a,"a5_pct"), a10_pct=med(a,"a10_pct"), target_nrmse_pct=first["target_nrmse_pct"],
                   core_repeats=len(a), full_repeats=len(b), selector_repeats=len(d),
                   **stats(a, "plain_overhead_ms", "core"), **stats(b, "overhead_ms", "full"),
                   **stats(a, "profile_overhead_ms", "instrumented"),
                   core_wall_ms=med(a,"plain_wall_ms"), core_reader_ms=med(a,"plain_reader_ms"),
                   full_wall_ms=med(b,"wall_ms"), full_reader_ms=med(b,"reader_ms"),
                   first_ms=med(a,"plain_first_ms"), gaps_ms=med(a,"plain_gaps_ms"),
                   max_gap_ms=med(a,"plain_max_gap_ms"), tail_ms=med(a,"plain_tail_ms"),
                   core_us_per_measured=med(a,"cost_per_sample_us"),
                   core_ms_per_input_mp=med(a,"cost_per_input_mp_ms"),
                   core_threshold5_us=threshold(a,5), core_threshold10_us=threshold(a,10),
                   full_threshold5_us=threshold(b,5), full_threshold10_us=threshold(b,10),
                   full_d4_ms=med(b, "d4_ms"), legacy_d4_ms=med(d,"d4_ms"),
                   legacy_local_fft_score_ms=med(d,"local_fft_score_ms"),
                   legacy_other_ms=med(d, "select_rest_ms"), legacy_selector_ms=med(d,"selector_ms"),
                   **{k+"_ms": med(a,k+"_ms") for k in GROUPS+("phase","order","fit","predict","output")},
                   full_map_before_ms=med(b,"detail_map_ms"), full_map_after_ms=med(b,"refit_map_ms"),
                   full_ensemble_k10_ms=med(b,"ensemble_k10_ms"),
                   core_route_count=len({e["route_sha256"] for e in a}),
                   full_route_count=len({e["route_sha256"] for e in b}),
                   same_route_pairs=sum(vals(a,"same_route")), same_output_pairs=sum(vals(a,"same_output")),
                   max_output_delta_pct=max(vals(a,"output_delta_pct"), default=None),
                   replay_ms=first["replay_ms"], replay_bitwise=first["replay_match"])
        summary.append(row)
        components.append(dict(**tag, core_mean_ms=avg(a,"plain_overhead_ms"),
            profile_mean_ms=avg(a,"profile_overhead_ms"), **details(a,COSTS), **details(a,GROUPS,"group_"),
            full_mean_ms=avg(b,"overhead_ms"), **details(b,FULL,"full_"),
            legacy_mean_ms=avg(d,"selector_ms"), **details(d,("d4","local_fft_score","select_rest"),"legacy_")))
        by_stage = group([h for z in a for h in by_run[key + (z["repeat"],)]], ("stage",))
        for k in sorted(by_stage, key=lambda k: int(k[-1]) or 99):
            h = by_stage[k]
            stages.append(dict(**tag, stage=k[-1], method=" | ".join(sorted({x["method"] for x in h})),
                repeats=len(h), new_points=med(h,"new_points"), cum_points=med(h,"cum_points"),
                pool_points=med(h,"pool_points"), batches=med(h,"batches"),
                **stats(h,"overhead_ms","overhead"), mean_ms=avg(h, "overhead_ms"),
                **details(h,COSTS), **details(h,GROUPS,"group_")))
    write(folder,"summary",summary)
    write(folder,"components_mean",components)
    write(folder,"stage_summary",stages)
    if (folder / "short_trials.csv").is_file():
        short = []
        for key, rows in sorted(group(load(folder,"short_trials")).items(), key=lambda k: (int(k[0][0]),k[0][1:])):
            main = med(by_core[key],"plain_overhead_ms")
            mid = med(rows,"overhead_ms")
            short.append(dict(**dict(zip(KEYS,key)), n=len(rows), mixed_ms=main,
                              **stats(rows,"overhead_ms","short"), change_pct=100*(mid/main-1)))
        write(folder, "short_summary", short)
    print(f"{len(summary)} settings, {len(c)} core pairs, {len(st)} stage/finish rows, "
          f"{len(f)} complete runs, {len(l)} original selector trials. Time and count checks passed.")


if __name__ == "__main__":
    CLI = argparse.ArgumentParser(description=__doc__)
    CLI.add_argument("directory", type=Path)
    make(CLI.parse_args().directory)
