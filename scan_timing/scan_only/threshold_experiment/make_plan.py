"""Generate pilot, threshold sweep, refinement and held-out delay schedules."""
import argparse
import csv
import heapq
import math
import random
from pathlib import Path
import statistics as st

from analyze import bracket, getfiles, group, key, read_rows, table


def plan_queues(jobs, order, old):
    rng=random.Random(7789)
    def cost(j):
        return int(old[j[0]]["M"])*j[3]/1000
    def large_first(v):
        rng.shuffle(v)
        v.sort(key=lambda r:-(math.floor(cost(r)/25)+rng.random()))
        return v
    if order=="rounds":
        output=[]
        for rep in sorted(set(j[2] for j in jobs)):
            seq=[j for j in jobs if j[2]==rep]
            if rep==3:
                large_first(seq)
            else:
                rng.shuffle(seq)
            output.extend(seq)
        return output
    if order=="pilot":
        rng.shuffle(jobs)
        jobs.sort(key=lambda r:-int(old[r[0]]["M"])*r[3])
        return jobs
    if order=="serial":
        return jobs
    return large_first(jobs)


def make_sweep(old, runs):
    pilots=group([r for r in runs if r["phase"]=="pilot"])
    jobs=[]
    for k in sorted(old):
        if len(pilots[k])!=3:
            raise RuntimeError(f"Missing pilot at {k}")
        center=st.median(z["control_ms"] for z in pilots[k])
        width=.25 if center>=150 else .4
        for p in (1,3):
            for label,factor in [("lo",1-width),("mid",1),("hi",1+width)]:
                d=center*(100-p)/(p*int(old[k]["M"]))*factor
                for rep in range(1,4):
                    jobs.append((k,f"t{p}{label}",rep,d))
    return jobs


def extension(runs, phase, narrow=True):
    fitted=table(runs)
    jobs=[]
    for k,pts in sorted(fitted.items()):
        todo=[]
        for p in (1,3):
            crossing=bracket(pts,p)
            target=(100-p)/p
            low,hi=pts[0],pts[-1]
            if not crossing:
                if hi["fitted_ratio"]<target:
                    last=hi["requested_ms"]
                    d=max(1.40,1.24*target/hi["fitted_ratio"])*last
                    todo.append((f"above{p}",d))
                    if d/last>1.62:
                        todo.append((f"between{p}",math.sqrt(d*last)))
                elif low["fitted_ratio"]>target:
                    todo.append((f"below{p}",low["requested_ms"]*min(.68,.75*target/low["fitted_ratio"])))
                else:
                    raise ValueError("Non-unique fit")
            elif narrow and crossing["relative_width"]>.50:
                d=math.sqrt(crossing["lower_requested_ms"]*crossing["upper_requested_ms"])
                todo.append((f"narrow{p}",d))
        seen=set()
        for label,d in todo:
            if round(d,8) not in seen:
                seen.add(round(d,8))
                jobs.extend((k,label,rep,d) for rep in (1,2,3))
    return jobs


def confirmation(runs):
    jobs=[]
    for k,pts in sorted(table(runs).items()):
        for p in (1,3):
            level=bracket(pts,p)
            if level is None:
                raise RuntimeError(f"No bracket for {k} {p}")
            for rep in (1,2,3):
                jobs.append((k,"p"+str(p),rep,level["request_at_crossing_ms"]))
    return jobs


def create(phase,folder,old):
    order="rounds"
    if phase=="pilot":
        order="pilot"
        jobs=[(k,label,1,d) for k,z in old.items()
              for label,d in (("old1",float(z["t_1pct_ms"])),("old3",float(z["t_3pct_ms"])),("one",1.0))]
    elif phase=="sweep":
        jobs=make_sweep(old,getfiles(folder))
    elif phase.startswith("extend"):
        order="long"
        i=int(phase[6:])
        data=[r for r in getfiles(folder)
              if r["phase"]=="sweep" or (r["phase"].startswith("extend") and int(r["phase"][6:])<i)]
        if len(table(data))!=48 or any(v["repeats"]!=3 for pts in table(data).values() for v in pts):
            raise RuntimeError("Finish all prior runs")
        jobs=extension(data,phase,narrow=i<3)
    elif phase=="validate":
        jobs=confirmation(getfiles(folder))
    elif phase=="serial":
        order="serial"
        jobs=[(k,label,rep,d) for k,label,rep,d in confirmation(getfiles(folder))
              if k in ((5,"complex","Multi-RBF"),(7,"real","Multi-KNN")) and rep==1]
    else:
        raise ValueError("Unknown phase")
    return plan_queues(jobs,order,old)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase")
    p.add_argument("runs",type=Path)
    p.add_argument("directory",type=Path)
    p.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--baseline", type=Path, help="Directory of the Scan Only results for this study.")
    args=p.parse_args()
    baseline = args.baseline or args.source / "results"
    old={key(z):z for z in read_rows(baseline/"summary.csv")}
    plan=create(args.phase,args.runs,old)
    if not plan:
        print("All crossings bracketed with current settings")
        return
    args.directory.mkdir(exist_ok=True,parents=True)
    target=args.directory/(args.phase+".csv")
    q=[0.]*(1 if args.phase=="serial" else 16)
    with target.open("x",newline="") as h:
        w=csv.writer(h,lineterminator="\n")
        w.writerow("phase case mode model label rep request_ms start_offset_s".split())
        for ix,(k,label,rep,d) in enumerate(plan):
            w.writerow([args.phase,*k,label,rep,format(d,".8f"),round((ix%16)*.275,3)])
            heapq.heapreplace(q,q[0]+int(old[k]["M"])*d/1000)
    print(target.name,len(plan),"scheduled scans, about",round(max(q)),"s excluding control")


if __name__=="__main__":
    main()
