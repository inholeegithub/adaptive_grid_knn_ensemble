"""Summarize repeated scans and separate measured elapsed times from time-model predictions."""
import argparse
import csv
import itertools
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

def key(r):
    return int(r["case"]), r["mode"], r["model"]

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))

def groups(rows):
    data = defaultdict(list)
    for r in rows:
        data[key(r)].append(r)
    return data

def check(r):
    a, c, w, p, o, e, q = (float(r[x]) for x in
        ("acquisition_ms", "control_ms", "scan_wall_ms", "post_stop_ms",
         "output_ms", "core_wall_ms", "core_overhead_ms"))
    m, n = int(r["measured"]), int(r["n10"])
    close = lambda x, y: math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-7)
    if not (0 < m < n and 0 < float(r["decision_after_last_read_ms"]) < c and
            close(a+c, w) and close(w+p+o, e) and close(c+p+o, q)
            and close(float(r["eval_ms"])+float(r["delay_block_ms"]), a)
            and close(m*float(r["effective_ms"]), a)
            and close(100*c/w, float(r["share_pct"]))
            and close(n*a/(m*w), float(r["modeled_speedup"]))):
        raise ValueError(f"Time or sample mismatch for {key(r)}")

def summarize(folder):
    plain, delayed = (groups(read(folder / file)) for file in ("trials.csv", "delay.csv"))
    expected = list(itertools.product(range(1, 13), ("real","complex"), ("Multi-KNN","Multi-RBF")))
    if set(expected) != plain.keys() or plain.keys() != delayed.keys():
        raise ValueError("Missing scan conditions")
    repetitions = len(plain[expected[0]])
    result = []
    for k in expected:
        runs = plain[k]
        dr, = delayed[k]
        if (sorted(int(r["repeat"]) for r in runs) != list(range(1, repetitions+1))
                or any(float(r["requested_ms"]) for r in runs) or float(dr["requested_ms"]) <= 0):
            raise ValueError("Invalid repetition or delay")
        for r in runs + [dr]:
            check(r)
            for field in ("measured", "n10", "stages", "stop", "method", "f_max"):
                if r[field] != dr[field]:
                    raise ValueError(f"Different {field} in condition {k}")
        m, n = int(dr["measured"]), int(dr["n10"])
        proc = [float(r["control_ms"]) for r in runs]
        c = st.median(proc)
        q1, _, q3 = st.quantiles(proc, n=4, method="inclusive") if len(runs)>1 else (c,c,c)
        row = dict(case=k[0], mode=k[1], model=k[2], M=m, N10=n, stages=dr["stages"],
                   stop=dr["stop"], f_max=float(dr["f_max"]), repeats=len(runs),
                   routes=len({r["route_sha256"] for r in runs+[dr]}),
                   avoidance_pct=100*(1-m/n), speedup_limit=n/m,
                   control_ms=c, control_q1_ms=q1, control_q3_ms=q3,
                   core_overhead_ms=st.median(float(r["core_overhead_ms"]) for r in runs),
                   break_even_us=1000*c/(n-m), t_1pct_ms=99*c/m, t_3pct_ms=97*c/(3*m),
                   scan_at_1ms_ms=m+c, share_at_1ms_pct=100*c/(m+c))
        for t in (10, 100, 1000, 10000):
            row[f"speedup_at_{t}us"] = n*t/(m*t+1000*c)
        for f in ("requested_ms", "effective_ms", "acquisition_ms", "control_ms",
                  "scan_wall_ms", "share_pct", "modeled_speedup"):
            row["delay_"+f] = float(dr[f])
        result.append(row)
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    rows = summarize(args.folder)
    with (args.folder / "summary.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for col in ("control_ms", "speedup_limit", "speedup_at_10us", "speedup_at_100us",
                "speedup_at_1000us", "speedup_at_10000us", "share_at_1ms_pct",
                "break_even_us", "t_1pct_ms","t_3pct_ms", "delay_effective_ms",
                "delay_share_pct","delay_modeled_speedup"):
        values = [r[col] for r in rows]
        print(col, "min", min(values), "median", st.median(values), "max", max(values))
