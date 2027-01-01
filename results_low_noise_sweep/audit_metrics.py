"""Recompute grid-level outcomes from the unmerged raw files with the standard library."""
import argparse
import csv
from pathlib import Path
from math import isclose, fsum
from collections import defaultdict

HERE=Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def audit(repo,out):
    summary=read(out/"summary.csv")
    assert len(summary)==90
    tests=0
    matched=set()
    for cohort,path in (("selection",repo/"results_low_noise_validation"),("confirmation",out)):
        raw=read(path/"raw"/"scans.csv")
        for t in range(30,71,5):
            subs=defaultdict(list)
            ids=set()
            for r in raw:
                if r["policy"] not in ("adaptive","adaptive_spatial"):
                    continue
                use=float(r["noise_est_pct"])/100<=t/10000
                if use!=(r["policy"]=="adaptive_spatial"):
                    continue
                assert r["run_id"] not in ids
                ids.add(r["run_id"])
                ok=r["stop"] in ("stable","noise confirmed","confirmed")
                m=int(r["measured"])
                rec={"normal_n":int(ok),"points_total":m,"points_mean":m,"stage_mean":int(r["stage"]),
                     "n":1,"improved_n":int(use)}
                for k in (5,10):
                    n=int(r[f"N{k}"])
                    a=100*(n-m)/n
                    accurate=float(r[f"E{k}"])<=1
                    rec[f"mean_A{k}_pct"]=a
                    rec[f"false{k}_n"]=int(ok and not accurate)
                    rec[f"joint{k}_n"]=int(accurate and 2*m<=n)
                rec["success_n"]=int(ok and rec["joint5_n"] and rec["joint10_n"])
                rec["false_any_n"]=max(rec["false5_n"],rec["false10_n"])
                subs[(r["group"],r["kind"])].append(rec)
            for (group,kind),rows in subs.items():
                entry,=[s for s in summary if s["cohort"]==cohort and s["kind"]==kind and s["group"]==group
                        and float(s["threshold_pct"])==t/100]
                matched.add((cohort,group,kind,t))
                count=sum(r["normal_n"] for r in rows)
                for field in rows[0]:
                    v=fsum(r[field] for r in rows)
                    if "mean" in field:
                        v/=len(rows)
                    assert isclose(v,float(entry[field]),rel_tol=1.e-10,abs_tol=1.e-9),(field,v,entry[field])
                    if field.endswith("_n") and field!="improved_n":
                        pct=entry[field[:-2]+"_pct"]
                        d=count if field.startswith("false") else len(rows)
                        assert (not d and not pct) or (d and isclose(100*v/d,float(pct),rel_tol=1.e-10))
                tests+=len(rows)
    assert len(matched)==90 and tests==118800
    runs=read(out/"direct_checks.csv")
    assert len(runs)==144
    print(f"{tests:,} path selections and {len(matched)} summaries checked from raw files.")
    print(f"{len(runs)} live checks, {len({r['run_id'] for r in runs})} distinct scenes / conditions.")
    print("Largest absolute NRMSE difference in percentage points",
          max(float(r[f"abs_diff_E{k}_pp"]) for r in runs for k in (5,10)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=HERE.parent)
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    audit(args.repo.resolve(),args.out.resolve())
