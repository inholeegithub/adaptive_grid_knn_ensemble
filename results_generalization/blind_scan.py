"""Blind, paired Joint Scan evaluation against the fixed paper version. See README.md."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import types
from unittest.mock import patch

for var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import scipy
from threadpoolctl import threadpool_info

PAPER = "06643a9a5f779e1adcc18d786bfef55d8377b1ae"
SOURCE_SHA256 = "54a756bb2021cbccc683889c24dbfb78146dc03387ac8fa28b418c603de98e45"
ROOT = Path(__file__).resolve().parent
SEED = 20270101
B = 563
LEVELS = ("clean", "50", "40", "30")
BANDS = ("low", "mixed", "high")
COUNTS = (1, 3, 6)
WIDTHS = (.006, .015, .035)
ORDER = 1
GOOD = {"stable", "confirmed", "noise confirmed"}
M = None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_controller(repo):
    global M
    code = subprocess.check_output(["git", "-C", str(repo), "show", PAPER + ":scan_7stage_retrain.py"])
    if sha(code) != SOURCE_SHA256:
        raise RuntimeError("Paper controller checksum mismatch")
    mod = types.ModuleType("paper_controller")
    mod.__file__ = "scan_7stage_retrain.py"
    sys.modules[mod.__name__] = mod
    exec(compile(code, "scan_7stage_retrain.py@" + PAPER, "exec"), mod.__dict__)
    M = mod
    assert M.JOINT_EARLY_LOCAL and not M.JOINT_ADAPTIVE_ORDER and M.JOINT_REUSE
    assert M.BUDGET_CONTROL and M.TARGET_AVOIDANCE == .60 and M.JOINT_ERROR == .003
    assert M.FMAX_REL_TOL == .02 and M.NRMSE_TARGET == .01 and M.ENERGY_FRACTION == .99
    assert all(item["num_threads"] == 1 for item in threadpool_info() if item["user_api"] == "blas")


def design():
    """A pair changes one center only. Other centers, background and noise seeds are shared."""
    specs = []
    for band_id, band in enumerate(BANDS):
        for count in (0,) + COUNTS:
            for width_id, width in enumerate((0.,) if count == 0 else WIDTHS, 1):
                for rep in range(1, (10 if count == 0 else 5) + 1):
                    key = (SEED, band_id, count, width_id, rep)
                    r = np.random.default_rng(key)
                    base = dict(block=f"{band[0]}-{count}-{width_id}-{rep:02d}", band=band, count=count,
                                sigma=width, rep=rep, alpha=float(r.uniform(0, 2*np.pi)),
                                beta=float(r.uniform(0, 2*np.pi)), noise_seed=int(r.integers(1,2**62)))
                    points = []
                    while len(points) < count:
                        x,y = r.uniform(.12,.88,2)
                        if all(np.hypot(x-u, y-v) > .15 for u,v,_ in points):
                            points.append([float(x), float(y), int(r.choice([-1,1]))])
                    if count:
                        while True:
                            dist, along = r.uniform(.015,.045), r.uniform(.12,.88)
                            x,y = [(dist,along),(1-dist,along),(along,dist),(along,1-dist)][r.integers(4)]
                            if all(np.hypot(x-u,y-v) > .15 for u,v,_ in points[1:]):
                                break
                        alternate = [[float(x),float(y),points[0][2]]] + points[1:]
                        variants = [("interior",points), ("edge",alternate)]
                    else:
                        variants = [("none",points)]
                    for location, pts in variants:
                        specs.append(dict(field_id=f"F{len(specs)+1:03d}", **base, location=location, centers=pts))
    assert len(specs) == 300
    return specs


def waves(p):
    parts = [(2.,1.,p["alpha"]), (12.,7.,p["beta"])]
    return {"low":parts[:1],"mixed":parts,"high":parts[1:]}[p["band"]]


def components(p, x, y):
    """Broadcast over pairs or Cartesian axes. Only requested sites are used during acquisition."""
    tones = waves(p)
    osc = 0.
    for fx,fy,phase in tones:
        osc = osc + np.exp(1j*(2*np.pi*fx*x+phase))*np.exp(1j*(2*np.pi*fy*y))
    osc /= np.sqrt(len(tones))
    d = 0.
    for cx,cy,s in p["centers"]:
        d = d + s*np.exp(-.5*((x-cx)/p["sigma"])**2)*np.exp(-.5*((y-cy)/p["sigma"])**2)
    return .56 + .08*osc.real + .28*d, 2*np.pi*(.20*x+.35*y) + .32*osc.imag + 1.10*d


def signal(p, kind, x, y):
    a,phi = components(p,x,y)
    return a if kind == "real" else a*np.exp(1j*phi)


def point_sensor(p,kind,axis):
    """Use scalar libm in a fixed order, independent of batch shape, SIMD alignment or model."""
    scale=1/math.sqrt(len(waves(p)))
    osc=[([2*math.pi*fx*float(x)+angle for x in axis],
          [2*math.pi*fy*float(y) for y in axis]) for fx,fy,angle in waves(p)]
    gauss=[([s*math.exp(-.5*((float(x)-cx)/p["sigma"])**2) for x in axis],
            [math.exp(-.5*((float(y)-cy)/p["sigma"])**2) for y in axis]) for cx,cy,s in p["centers"]]
    xx=[2*math.pi*.20*float(x) for x in axis]
    yy=[2*math.pi*.35*float(y) for y in axis]
    def value(i,j):
        u=v=0.
        for wx,wy in osc:
            theta=wx[j]+wy[i]
            u+=math.cos(theta)
            v+=math.sin(theta)
        d=sum(dx[j]*dy[i] for dx,dy in gauss)
        a=.56+.08*(u*scale)+.28*d
        if kind=="real":
            return a
        phi=xx[j]+yy[i]+.32*(v*scale)+1.10*d
        return complex(a*math.cos(phi),a*math.sin(phi))
    return value


def rms_calibration(p, axis):
    """Calibrate simulator noise with a separable RMS. No two-dimensional clean map is made here."""
    ones = np.ones_like(axis)
    xparts,yparts = [.56*ones],[ones]
    w = .08/np.sqrt(len(waves(p)))
    for fx,fy,phase in waves(p):
        ax = 2*np.pi*fx*axis+phase
        ay = 2*np.pi*fy*axis
        xparts.extend([w*np.cos(ax),-w*np.sin(ax)])
        yparts.extend([np.cos(ay),np.sin(ay)])
    for cx,cy,s in p["centers"]:
        xparts.append(.28*s*np.exp(-.5*((axis-cx)/p["sigma"])**2))
        yparts.append(np.exp(-.5*((axis-cy)/p["sigma"])**2))
    x,y = np.array(xparts),np.array(yparts)
    return float(np.sqrt(np.sum((x@x.T)*(y@y.T)))/len(axis))


def noise(p, kind, shape):
    rng = np.random.default_rng([p["noise_seed"],int(kind=="complex")])
    z = rng.standard_normal(shape)
    if kind == "complex":
        z = z + 1j*rng.standard_normal(shape)
    return z / np.sqrt(np.mean(np.abs(z)**2))


def forbidden(*args, **kwargs):
    raise AssertionError("Reference access attempted before acquisition ended")


def blind(p, kind, model, level, grid, deviation, rms):
    """The controller receives only geometry, settings and a request-only instrument callback."""
    m = M
    count = 0
    requests = []
    amplitude = 0. if level=="clean" else rms*10**(-float(level)/20)
    point=point_sensor(p,kind,grid.x)
    dtype=float if kind=="real" else complex
    def read(stage, rc):
        nonlocal count
        count += len(rc)
        requests.append(rc.copy())
        iy,ix = rc.T
        obs=np.fromiter((point(i,j) for i,j in zip(iy,ix)),dtype=dtype,count=len(rc))
        if amplitude:
            obs = obs + deviation[iy,ix]*amplitude
        return obs

    with ExitStack() as stack:
        for name in ("_score_scan","_fill_reference","_reference_k10","_evaluate_k10","_audit_scan",
                     "_component_scores","estimate_ground_truth_f_max","make_reader"):
            stack.enter_context(patch.object(m,name,forbidden))
        sc=m._joint_sample(grid,kind,read,model,m.PHASE_CORRECTION,m.RBF_MEMBERS,m.ENERGY_FRACTION,
                           ORDER,"all",None,None,m.FMAX_BUDGET,detail_analysis=False)
        assert sc.get("ground_truth") is None
    assert np.array_equal(np.vstack(requests),sc["coords"])
    assert count == sc["n_measured"] == int(sc["mask"].sum()) == len(np.unique(np.ravel_multi_index(sc["coords"].T,grid.shape)))
    assert sum(v["new_measured"] for v in sc["history"])==count
    last = sc["history"][-1]
    path = np.column_stack([sc["coords"],sc["stages"]]).astype("<i4")
    route_hash = sha(path.tobytes())
    f = float(sc["f_max"])
    assert np.isfinite(f) and f>0
    assert sc["grid_k10"]["total"] == m.uniform_grid_stats(f,count,1.,1.,10)["total"]
    tag = f"{p['field_id']}-{kind}-{level}-{model}"
    row = {k:v for k,v in p.items() if k in ("field_id","block","count","sigma","location","band","rep")}
    row.update(run_id=tag,kind=kind,model=m.MODEL_NAMES[model],snr=level,stage=len(sc["history"]),
               stop=sc["stop_reason"],converged=int(sc["stop_reason"] in GOOD),method=sc["joint_method"],
               measured=count, f_hat=f, route_sha256=route_hash,
               readings_sha256=sha(sc["measured"][tuple(sc["coords"].T)].tobytes()),
               callback_reads=count, signal_rms=rms, noise_rms=amplitude)
    def pc(x):
        return 100*float(x) if x is not None else None
    steps=[dict(run_id=tag,stage=h["stage"],new=h["new_measured"],cumulative=h["cum_measured"],
                checked=h["checked"],method=h["method"],budget=h["budget"],frequency=h["stage_fmax"],
                change_pct=pc(h["frequency_change"]),pred_pct=pc(h["check_nrmse"]),
                adjusted_pct=pc(h["corrected_check"])) for h in sc["history"]]
    row.update(pred_pct=pc(last["check_nrmse"]),adjusted_pct=pc(last["corrected_check"]),
               change_pct=pc(last["frequency_change"]))
    return row,steps,sc["joint_surface"],sc["coords"],sc["measured"][tuple(sc["coords"].T)]


def score(p,kind,surface,side,cache):
    if side <= 1250:
        if side not in cache:
            ax = np.linspace(0.,1.,side)
            cache[side] = signal(p,kind,ax[None,:],ax[:,None])
        truth = cache[side]
        pred = surface((side,side))
        assert np.isfinite(pred).all()
        return 100*float(M._relative_error(pred,truth))
    # Large output grids can occur in low SNR scans. Evaluate every node in strips.
    axis = np.linspace(0.,1.,side)
    nrow = max(1, 250000//side)
    err,energy = 0.,0.
    full = surface((side,side))
    for i in range(0,side,nrow):
        y = axis[i:i+nrow,None]
        truth = signal(p,kind,axis[None,:],y)
        pred = full[i:i+nrow]
        assert np.isfinite(pred).all()
        err += float(np.vdot(pred-truth,pred-truth).real)
        energy += float(np.vdot(truth,truth).real)
    return 100*math.sqrt(err/energy)


def run_field(p):
    g=M.ScanGrid((B,B), (0.,1.), (0.,1.),regression_scaling="isotropic")
    rms=rms_calibration(p,g.x)
    held={}
    for kind in ("real","complex"):
        z=noise(p,kind,g.shape)
        held[kind]=[blind(p,kind,model,level,g,z,rms) for level in LEVELS for model in (1,2)]
    # Freeze all 16 scans on this scene before evaluating any ground-truth grid.
    results,history=[],[]
    for kind,runs in held.items():
        for left,right in zip(runs[::2],runs[1::2]):
            il,ir=[np.ravel_multi_index(r[-2].T,g.shape) for r in (left,right)]
            shared,a,b=np.intersect1d(il,ir,return_indices=True,assume_unique=True)
            assert len(shared)>=81 and np.array_equal(left[-1][a],right[-1][b])
            for item in (left,right):
                item[0]["shared_with_other_model"]=len(shared)
                item[0]["same_shared_values"]=1
        truth=signal(p,kind,g.x[None,:],g.y[:,None])
        assert abs(rms - np.sqrt(np.mean(np.abs(truth)**2)))<1.e-12
        f_star=M.estimate_ground_truth_f_max(truth,1.,1.,.99)
        cache={B:truth}
        z=noise(p,kind,g.shape)
        assert abs(np.sqrt(np.mean(np.abs(z)**2))-1.)<1.e-12
        for row,steps,fit,coords,observed in runs:
            at=tuple(coords.T)
            assert np.allclose(observed,truth[at]+row["noise_rms"]*z[at],rtol=0.,atol=1.e-13)
            row.update(f_star=f_star, f_shift_pct=100*(row["f_hat"]/f_star-1))
            errors={}
            for tag,freq in (("est",row["f_hat"]),("ref",f_star)):
                for k in (5,10):
                    s=M.uniform_grid_stats(freq,row["measured"],1.,1.,k)
                    n=s["nx"]
                    assert s["total"]==n*n and n==1+math.ceil(2*k*freq)
                    if n not in errors:
                        errors[n]=score(p,kind,fit,n,cache)
                    a=100*s["avoidance_ratio"]
                    e=errors[n]
                    prefix=f"{tag}{k}_"
                    row.update({prefix+"side":n,prefix+"N":n*n,prefix+"A_pct":a,prefix+"E_pct":e,
                                prefix+"joint":int(a>=50 and e<=1)})
                row[tag+"_both"]=row[tag+"5_joint"]*row[tag+"10_joint"]
            results.append(row)
            history.extend(steps)
    assert len(results)==16
    return results,history


def save(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,help="Fresh directory, or a partially completed run with a matching design")
    parser.add_argument("--repo",type=Path,default=ROOT.parent)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--smoke",action="store_true",help="Three preselected fields to test the pipeline")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    out=args.out.resolve()
    load_controller(args.repo)
    specs=design()
    if args.smoke:
        specs=[specs[i] for i in (0,149,261)]
    args.repo=args.repo.resolve()
    start=time.monotonic()
    work=out/"partial"
    options=dict(paper_commit=PAPER,controller_sha256=SOURCE_SHA256,runner_sha256=sha(Path(__file__).read_bytes()),
                 B=B, master_seed=SEED,noise=list(LEVELS),order=ORDER,design_sha256=sha(json.dumps(specs).encode()),
                 system=platform.system(),system_version=platform.mac_ver()[0] or platform.release(),
                 arch=platform.machine(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                 blas=[{k:d.get(k) for k in ("internal_api","version","num_threads","architecture")}
                       for d in threadpool_info() if d["user_api"]=="blas"],smoke=args.smoke)
    if out.exists():
        if not work.exists() or json.loads((out/"environment.json").read_text())!=options:
            raise ValueError("Use a fresh directory")
    else:
        work.mkdir(parents=True)
        (out/"environment.json").write_text(json.dumps(options,indent=2)+"\n")
        save(out/"fields.csv", [dict(p,centers=json.dumps(p["centers"])) for p in specs])
    def part(p):
        return work/(p["field_id"]+".json")
    jobs=[p for p in specs if not part(p).is_file()]
    np.random.default_rng(SEED).shuffle(jobs)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=load_controller,initargs=(args.repo,)) as pool:
        pending={pool.submit(run_field,p):p for p in jobs}
        for i,future in enumerate(as_completed(pending),1):
            spec=pending[future]
            rows,steps=future.result()
            dest=part(spec)
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps([rows,steps],allow_nan=False))
            tmp.replace(dest)
            if i<=5 or i%5==0 or i==len(jobs):
                print(f"{i}/{len(jobs)} fields, {time.monotonic()-start:.1f}s, {spec['field_id']} max side {max(r['est10_side'] for r in rows)}",flush=True)
    allrows,allsteps=[],[]
    for p in specs:
        r,h=json.loads(part(p).read_text())
        allrows.extend(r)
        allsteps.extend(h)
    assert len(set(r["run_id"] for r in allrows))==16*len(specs)
    save(out/"runs.csv",allrows)
    save(out/"stages.csv",allsteps)
    print(f"{len(allrows)} scans, {len(allsteps)} stages. Complete.",flush=True)


if __name__=="__main__":
    main()

