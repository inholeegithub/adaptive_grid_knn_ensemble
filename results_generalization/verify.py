"""Cross-check design, definitions, clean spectra, acquisition logs and selected blind replays."""
import argparse
import csv
import json
import math
from pathlib import Path
import itertools
import blind_scan as b
import numpy as np

def tables(f):
    with f.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))


def truth(p,t,n):
    y,x=np.ogrid[0:1:complex(0,n),0:1:complex(0,n)]
    ang1=2*np.pi*(2*x+y)+p["alpha"]
    ang2=2*np.pi*(12*x+7*y)+p["beta"]
    if p["band"]=="low":
        c,s=np.cos(ang1),np.sin(ang1)
    elif p["band"]=="high":
        c,s=np.cos(ang2),np.sin(ang2)
    else:
        c=(np.cos(ang1)+np.cos(ang2))/math.sqrt(2)
        s=(np.sin(ang1)+np.sin(ang2))/math.sqrt(2)
    d=sum(sign*np.exp(-((x-xx)**2+(y-yy)**2)/(2*p["sigma"]**2)) for xx,yy,sign in p["centers"])
    a=.56+.08*c+.28*d
    assert a.min()>0
    return a if t=="real" else a*np.exp(1j*(2*np.pi*(.20*x+.35*y)+.32*s+1.10*d))


def frequency(z,h,idx):
    w=(z-(z*h).sum()/h.sum())*h
    spec=abs(np.fft.fft2(w))**2
    spec[0,0]=0
    energy=np.bincount(idx.ravel(),weights=spec.ravel())
    r2=np.searchsorted(np.cumsum(energy),.99*energy.sum())
    return math.sqrt(r2)*(len(z)-1)/len(z)


def check(out,repo):
    b.load_controller(repo)
    meta=json.loads((out/"environment.json").read_text())
    assert b.sha(Path(b.__file__).read_bytes())==meta["runner_sha256"]
    assert b.sha(json.dumps(b.design()).encode())==meta["design_sha256"]
    fields=tables(out/"fields.csv")
    spec={p["field_id"]:p for p in b.design()}
    for p in fields:
        for k,v in p.items():
            assert str(spec[p["field_id"]][k])==v or (k=="centers" and spec[p["field_id"]][k]==json.loads(v))
    assert len(fields)==300
    logs={}
    for s in tables(out/"stages.csv"):
        logs.setdefault(s["run_id"],[]).append(s)
    rows=tables(out/"runs.csv")
    ids={(p,k,m,t) for p,k,m,t in itertools.product(spec,("real","complex"),("Multi-KNN","Multi-RBF"),b.LEVELS)}
    assert {(r["field_id"],r["kind"],r["model"],r["snr"]) for r in rows}==ids
    assert len(rows)==len(logs)==len(ids)==4800 and set(logs)==set(r["run_id"] for r in rows)
    grouped={}
    for r in rows:
        grouped.setdefault((r["field_id"],r["kind"]),[]).append(r)
        n=int(r["measured"])
        assert n==int(r["callback_reads"])
        history=logs[r["run_id"]]
        assert len(history)==int(r["stage"])<=7
        total=0
        for stage,s in enumerate(history,1):
            total+=int(s["new"])
            assert stage==int(s["stage"]) and total==int(s["cumulative"])
        assert total==n and float(history[-1]["frequency"])==float(r["f_hat"])
        assert int(r["converged"])==int(r["stop"] in {"noise confirmed","confirmed","stable"})
        if int(r["converged"]):
            residual=r["adjusted_pct"] if r["stop"]=="noise confirmed" else r["pred_pct"]
            assert float(r["change_pct"])<=2+1.e-12 and float(residual)<=1+1.e-12
        for basis,f in (("est","f_hat"),("ref","f_star")):
            flags=[]
            for k in (5,10):
                kk=basis+str(k)+"_"
                side=1+math.ceil(2*k*float(r[f]))
                assert int(r[kk+"side"])==side and int(r[kk+"N"])==side*side
                assert math.isclose(float(r[kk+"A_pct"]),100*(side*side-n)/(side*side),abs_tol=5.e-12)
                e=float(r[kk+"E_pct"])
                assert math.isfinite(e) and e>=0
                flags.append(2*n<=side*side and e<=1.)
                assert int(r[kk+"joint"])==flags[-1]
            assert int(r[basis+"_both"])==all(flags)
        if r["snr"]=="clean":
            assert not float(r["noise_rms"])
        else:
            assert abs(20*math.log10(float(r["signal_rms"])/float(r["noise_rms"]))-float(r["snr"]))<1.e-10
    assert all(int(r["same_shared_values"])==1 for r in rows)
    paired={}
    for r in rows:
        paired.setdefault((r["field_id"],r["kind"],r["snr"]),[]).append(r)
    common=0
    for rs in paired.values():
        shared=[int(r["shared_with_other_model"]) for r in rs]
        assert len(rs)==2 and shared[0]==shared[1] and 81<=shared[0]<=min(int(r["measured"]) for r in rs)
        common+=shared[0]
    print(f"Identical simulated readings on {common:,} shared coordinates across 2,400 model pairs.",flush=True)
    print("Verified all 4,800 unique configurations and",sum(map(len,logs.values())),"stage entries.",flush=True)
    n=b.B
    h=np.outer(np.hanning(n),np.hanning(n))
    j=np.minimum(np.arange(n),n-np.arange(n))**2
    idx=j[:,None]+j[None,:]
    for (name,kind),rs in grouped.items():
        ref=truth(spec[name],kind,n)
        f=frequency(ref,h,idx)
        rms=np.sqrt(np.mean(abs(ref)**2))
        for r in rs:
            assert abs(rms-float(r["signal_rms"]))<1.e-12
            assert abs(f-float(r["f_star"]))<1.e-10
    print("600 independent clean maps checked by direct formulas, including signal RMS and FFT energy by squared radius.",flush=True)
    # One replay per band, field, pilot and noise stratum. The sample is fixed independently of the result.
    rng=np.random.default_rng(715233)
    tests=0
    worst=0.
    for band,kind,model,level in itertools.product(b.BANDS,("real","complex"),(1,2),b.LEVELS):
        pool=[r for r in rows if (r["band"],r["kind"],r["model"],r["snr"])==(band,kind,b.M.MODEL_NAMES[model],level)]
        r=pool[rng.integers(len(pool))]
        p=spec[r["field_id"]]
        grid=b.M.ScanGrid((n,n),(0.,1.),(0.,1.))
        a,hist,surface,coords,obs=b.blind(p,kind,model,level,grid,b.noise(p,kind,(n,n)),b.rms_calibration(p,grid.x))
        assert a["route_sha256"]==r["route_sha256"] and a["stop"]==r["stop"]
        assert a["readings_sha256"]==r["readings_sha256"]
        for prefix in ("est5_","est10_","ref5_","ref10_"):
            size=int(r[prefix+"side"])
            target=truth(p,kind,size)
            prediction=surface((size,size))
            error=100*math.sqrt((abs(prediction-target)**2).sum()/(abs(target)**2).sum())
            deviation=abs(error-float(r[prefix+"E_pct"]))
            worst=max(worst,deviation)
            assert np.isclose(error,float(r[prefix+"E_pct"]),rtol=5.e-9,atol=1.e-7),(r["run_id"],deviation)
            tests+=1
    print(f"48 replays reproduced the full route, observations and termination. {tests} grid errors independently verified, max difference {worst:.6g} percentage points.")
    sums=tables(out/"summary.csv")
    for s in sums:
        sub=s["subset"]
        tests=[r for r in rows if sub=="all" or (int(r["count"])>0)==(sub=="defects")]
        if s["group"]!="overall":
            tests=[r for r in tests if "|".join(r[k] for k in s["group"].split("+"))==s["level"]]
        key=s["grid"]+s["k"]+"_"
        assert len(tests)==int(s["n"])
        successes=sum(2*int(r["measured"])<=int(r[key+"N"]) and float(r[key+"E_pct"])<=1 for r in tests)
        assert successes==int(s["joint_n"]) and abs(100*successes/len(tests)-float(s["joint_pct"]))<1.e-10
        assert abs(float(np.median([float(r[key+"A_pct"]) for r in tests]))-float(s["A_median_pct"]))<1.e-10
    print("All",len(sums),"aggregate rows reconciled with scan counts, joint rates and medians.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path,nargs="?",default=b.ROOT)
    ap.add_argument("--repo",type=Path,default=b.ROOT.parent)
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    check(args.folder,args.repo)

