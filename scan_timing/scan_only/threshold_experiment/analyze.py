"""Summarize Scan Only thresholds from recorded batch delays and stopping timestamps."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st


def key(r):
    return int(r["case"]),r["mode"],r["model"]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def emit(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def identity(k):
    return dict(case=k[0],mode=k[1],model=k[2])


def group(rows, by=key):
    result = defaultdict(list)
    for z in rows:
        result[by(z)].append(z)
    return result


def getfiles(folder):
    return [json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))
            if not f.name.startswith(("progress-","env-"))]


def med(rows, name):
    return st.median(float(z[name]) for z in rows)


def monotone(data):
    # Equal-weight least squares for an increasing sequence of acquisition/control ratios.
    pools = []
    for value in data:
        pools.append((value, 1))
        while len(pools) > 1 and pools[-2][0] / pools[-2][1] > pools[-1][0] / pools[-1][1]:
            y,n = pools.pop()
            x,m = pools.pop()
            pools.append((x+y, n+m))
    return [total/n for total,n in pools for _ in range(n)]


def level_data(rows):
    values = []
    for d, subset in group(rows, lambda z: float(z["requested_ms"])).items():
        t = med(subset,"effective_ms")
        ratios = [float(z["acquisition_ms"])/float(z["control_ms"]) for z in subset]
        r = st.median(ratios)
        values.append(dict(**identity(key(subset[0])), phase=subset[0]["phase"],
                           label=subset[0]["label"], repeats=len(subset),
                           requested_ms=d, effective_ms=t, control_ms=med(subset,"control_ms"),
                           share_pct=med(subset,"share_pct"), ratio=r,
                           min_share_pct=min(float(z["share_pct"]) for z in subset),
                           max_share_pct=max(float(z["share_pct"]) for z in subset)))
    values.sort(key=lambda z:z["effective_ms"])
    for z,r in zip(values,monotone([z["ratio"] for z in values])):
        z.update(fitted_ratio=r, fitted_share_pct=100/(1+r))
    return values


def bracket(points, p):
    target = (100-p)/p
    for a,b in zip(points,points[1:]):
        if a["fitted_ratio"] <= target <= b["fitted_ratio"] and a["fitted_ratio"] < b["fitted_ratio"]:
            w = (target-a["fitted_ratio"])/(b["fitted_ratio"]-a["fitted_ratio"])
            x = a["effective_ms"]*(1-w) + b["effective_ms"]*w
            d = a["requested_ms"]*(1-w) + b["requested_ms"]*w
            if not (a["share_pct"] >= p >= b["share_pct"]):
                raise ArithmeticError("Observed medians do not straddle the target")
            return dict(target_pct=p, experimental_ms=x, request_at_crossing_ms=d,
                        lower_effective_ms=a["effective_ms"], lower_share_pct=a["share_pct"],
                        upper_effective_ms=b["effective_ms"], upper_share_pct=b["share_pct"],
                        lower_requested_ms=a["requested_ms"], upper_requested_ms=b["requested_ms"],
                        left_ratio=a["fitted_ratio"], right_ratio=b["fitted_ratio"],
                        fraction=w, relative_width=(b["effective_ms"]-a["effective_ms"])/x,
                        pooled_endpoint=int(any(abs(z["ratio"]-z["fitted_ratio"])>1.e-10 for z in (a,b))))
    return None


def used(z):
    return z["phase"]=="sweep" or z["phase"].startswith("extend")


def table(rows):
    return {k:level_data(q) for k,q in group([z for z in rows if used(z)]).items()}
def verify(runs, baseline):
    old = {key(z):z for z in read_rows(baseline/"summary.csv")}
    delay = {key(z):z for z in read_rows(baseline/"delay.csv")}
    orig = group(read_rows(baseline/"trials.csv"))
    if len(old)!=48 or set(group(runs))!=set(old) or len(set(z["id"] for z in runs))!=len(runs):
        raise ValueError("Missing or repeated trials")
    batches = []
    for k,prev in old.items():
        c = med(orig[k],"control_ms")
        for p in (1,3):
            if not math.isclose(c * (100-p)/(p*int(prev["M"])),float(prev[f"t_{p}pct_ms"]),rel_tol=1.e-10):
                raise ValueError("Invalid prediction in earlier summary")
    for r in runs:
        a=delay[key(r)]
        if not all(str(r[q])==a[q] for q in ("measured","n10","input_ny","input_nx","method","stages","stop","batches","f_max")):
            raise ValueError("Different count, stage, spectrum or method in "+r["id"])
        entries=r["batch_log"]
        t=r["start_ns"]
        n=acq=dt=ctrl=0
        for i,(m,x,y,z) in enumerate(entries,1):
            if not t<=x<=y<=z<=r["stop_ns"] or z-y+1000 < m*r["requested_ms"]*1e6:
                raise ArithmeticError("Delay or timer ordering failure")
            batches.append(dict(id=r["id"],batch=i,points=m,measurement_start_ns=x,
                              evaluation_end_ns=y,measurement_end_ns=z,requested_ms=m*r["requested_ms"],
                              actual_wait_ms=(z-y)/1e6,evaluation_ms=(y-x)/1e6))
            n+=m
            acq+=z-x
            dt+=z-y
            ctrl+=x-t
            t=z
        ctrl+=r["stop_ns"]-t
        w=r["stop_ns"]-r["start_ns"]
        if not (acq+ctrl==w and r["measured"]==n and r["batches"]==len(entries) and ctrl>0):
            raise ArithmeticError("Count or duration check failed")
        expected=dict(scan_wall_ms=w/1e6,acquisition_ms=acq/1e6,control_ms=ctrl/1e6,
                      delay_block_ms=dt/1e6,eval_ms=(acq-dt)/1e6,effective_ms=acq/(n*1.e6),
                      share_pct=100*ctrl/w,decision_after_last_read_ms=(r["stop_ns"]-t)/1e6)
        if not all(math.isclose(r[c],v,rel_tol=1.e-11,abs_tol=1.e-8) for c,v in expected.items()):
            raise ArithmeticError("Trial cannot be reconstructed from its batches")
    return old,batches


def summarize(runs, old, verify_complete=True):
    data=group(runs)
    fitted=table(runs)
    levels=[]
    limits=[]
    summary=[]
    for k,z in old.items():
        points=fitted[k]
        if len(points)<6 or any(v["repeats"]!=3 for v in points):
            raise ValueError("Incomplete delay triplets")
        levels.extend(points)
        krows=data[k]
        pilot={r["label"]:r for r in krows if r["phase"]=="pilot"}
        row=dict(**identity(k),M=int(z["M"]),N10=int(z["N10"]),stages=int(z["stages"]),
                 baseline_control_ms=float(z["control_ms"]),settings=len(points))
        for p in (1,3):
            crossing=bracket(points,p)
            if not crossing:
                raise ValueError(f"Extend the measured interval for {k} at {p}%")
            pred=float(z[f"t_{p}pct_ms"])
            trial=pilot["old"+str(p)]
            if abs(pred-trial["requested_ms"]) > 1.e-7:
                raise ValueError("Wrong pilot request")
            t=crossing["experimental_ms"]
            dx=t-pred
            extra=dict(difference_ms=dx,change_pct=100*dx/pred,
                       pilot_requested_ms=trial["requested_ms"],pilot_effective_ms=trial["effective_ms"],
                       pilot_observed_pct=trial["share_pct"])
            check=[q for q in krows if q["phase"]=="validate" and q["label"]==f"p{p}"]
            if verify_complete and len(check)!=3:
                raise ValueError("Need three separate confirmation runs")
            if check:
                if any(abs(v["requested_ms"]-crossing["request_at_crossing_ms"])>1.e-7 for v in check):
                    raise ValueError("Incorrect validation input")
                extra.update(check_effective_ms=med(check,"effective_ms"), check_pct=med(check,"share_pct"),
                             check_low_pct=min(v["share_pct"] for v in check),
                             check_high_pct=max(v["share_pct"] for v in check),
                             check_residual_pp=med(check,"share_pct")-p)
            limits.append(dict(**identity(k), predicted_ms=pred,**crossing,**extra))
            cols=dict(predicted_ms=pred,experimental_ms=t,difference_ms=dx,
                     change_pct=100*dx/pred,requested_ms=crossing["request_at_crossing_ms"])
            if check:
                cols.update(check_pct=extra["check_pct"],check_residual_pp=extra["check_residual_pp"])
            row.update({f"p{p}_{col}":val for col,val in cols.items()})
        if row["p3_experimental_ms"]>=row["p1_experimental_ms"]:
            raise ValueError("Reversed thresholds")
        summary.append(row)
    return summary,limits,levels


def aggregate(limits):
    result=[]
    for cohort in ("all","real","complex","real Multi-KNN","real Multi-RBF","complex Multi-KNN","complex Multi-RBF"):
        for p in (1,3):
            z=[r for r in limits if r["target_pct"]==p and cohort in
               ("all",r["mode"],r["mode"]+" "+r["model"])]
            cv=[abs(r["check_residual_pp"]) for r in z]
            stats=dict(group=cohort, target_pct=p, n=len(z),median_predicted_ms=med(z,"predicted_ms"),
                       median_experimental_ms=med(z,"experimental_ms"),
                       median_difference_ms=med(z,"difference_ms"),median_paired_change_pct=med(z,"change_pct"),
                       median_at_prediction_pct=med(z,"pilot_observed_pct"),
                       minimum_ms=min(v["experimental_ms"] for v in z),
                       maximum_ms=max(v["experimental_ms"] for v in z),
                       above_prediction=sum(v["difference_ms"]>0 for v in z),
                       median_validation_pct=med(z,"check_pct"),median_absolute_error_pp=st.median(cv),
                       within_ten_percent=sum(e<=.1*p for e in cv))
            result.append(stats)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--baseline", type=Path, help="Directory of the Scan Only results for this study.")
    args=parser.parse_args()
    runs=getfiles(args.runs)
    old,batches=verify(runs, args.baseline or args.source / "results")
    summary,limits,levels=summarize(runs,old)
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    emit(out/"summary.csv",summary)
    emit(out/"thresholds.csv",limits)
    emit(out/"groups.csv",aggregate(limits))
    emit(out/"levels.csv",levels)
    emit(out/"trials.csv",[{k:v for k,v in row.items() if k!="batch_log"} for row in runs])
    emit(out/"batches.csv",batches)
    env=[json.loads(path.read_text()) for path in sorted(args.runs.glob("env-*.json"))]
    (out/"environment.json").write_text(json.dumps(env,indent=2)+"\n")
    for p in (1,3):
        selected=[r for r in limits if r["target_pct"]==p]
        print(p, "pct: median predicted, measured, paired change (%), validation share (%)",
              *(med(selected,c) for c in ["predicted_ms","experimental_ms","change_pct","check_pct"]))
    print(len(summary),"conditions,",len(runs),"trials,",len(batches),"batches")


if __name__ == "__main__":
    main()
