"""Frozen independent replication for three Joint Scan policies. Run with Python assertions enabled."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

SEED = 8928135823523254608
RULES = {"baseline": "baseline", "adaptive_030": "0.30", "adaptive_075": "0.75"}
FILES = {
    "scan_7stage_retrain.py": "972f3d869e6bbdf6ec8d67e5ca355c53c02c6e2d9f65a22c7ad59c1931d3236f",
    "results_generalization/blind_scan.py": "379be9ff2f7ae603067725b2534563a5ec281406c1ab93f23d4aae81b9487832",
    "results_adaptive_stopping/run.py": "cc74fc8c69da6451686609c116aef7d2098ffca106f9c98ab9b2602dc855590f"
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initialize(repo):
    global bench, sim, np
    for path, expected in FILES.items():
        if sha(repo/path) != expected:
            raise RuntimeError(f"Source mismatch in {path}. Use the frozen study version.")
    sys.path.insert(0, str(repo/'results_adaptive_stopping'))
    import run as bench
    bench.setup(repo)
    sim = bench.sim
    np = bench.np
    assert sim.SEED == 20270101 and sim.B == 563 and sim.ORDER == 1
    assert sim.LEVELS == ('clean','50','40','30')
    assert sim.GOOD == {"stable", "confirmed", "noise confirmed"}


def design(repo):
    original = sim.design()
    with (repo/'results_generalization/fields.csv').open(encoding='utf-8-sig') as f:
        old = list(csv.DictReader(f))
    assert len(original)==len(old)==300
    for prior, stored in zip(original, old):
        assert prior["field_id"]==stored["field_id"] and prior["centers"]==json.loads(stored["centers"])
        assert prior["alpha"]==float(stored["alpha"]) and prior["beta"]==float(stored["beta"])
        assert prior["noise_seed"]==int(stored["noise_seed"])
    old_seed = sim.SEED
    try:
        sim.SEED = SEED
        new = sim.design()
    finally:
        sim.SEED = old_seed
    for a,b in zip(original,new,strict=True):
        assert all(a[k]==b[k] for k in ('block','count','sigma','rep','location','band'))
        b['block'] = 'H-'+b['block']
        b['field_id'] = 'H'+b['field_id'][1:]
    def tags(dataset,field):
        if field=='centers':
            return {tuple(x[:2]) for p in dataset for x in p['centers']}
        if field=='scene':
            return {json.dumps([sim.waves(p),p['centers']]) for p in dataset}
        return {p[field] for p in dataset}
    independent = {}
    for k in ('alpha','beta','noise_seed','centers','scene','block','field_id'):
        new_tags,old_tags = tags(new,k),tags(original,k)
        independent[k] = dict(unique_new=len(new_tags),overlap=len(old_tags&new_tags))
        assert not old_tags&new_tags
    assert independent['block']['unique_new']==independent['noise_seed']['unique_new']==165
    assert independent['scene']['unique_new']==len(new)==300
    return new, independent


def run_scene(spec):
    rows, stages, shared = [], [], []
    paths = {}
    original = bench.core
    def record(*args, **kwargs):
        result=original(*args,**kwargs)
        rc = result["coords"]
        loc=np.ravel_multi_index(rc.T,(sim.B,sim.B))
        observed=result["measured"][tuple(rc.T)]
        order=np.argsort(loc)
        saved.append((loc[order],observed[order]))
        return result
    bench.core=record
    try:
        for label, arg in RULES.items():
            saved=[]
            scans, history=bench.run_one(spec,arg)
            assert len(scans)==len(saved)==16
            paths[label]={r['run_id']:obs for r,obs in zip(scans,saved,strict=True)}
            rows.extend(dict(policy=label,**r) for r in scans)
            stages.extend(dict(policy=label,**s) for s in history)
    finally:
        bench.core=original
    for left,right in itertools.combinations(RULES,2):
        assert paths[left].keys()==paths[right].keys()
        for key in paths[left]:
            il,vl=paths[left][key]
            ir,vr=paths[right][key]
            common,a,b=np.intersect1d(il,ir,assume_unique=True,return_indices=True)
            assert len(common)>=81 and np.array_equal(vl[a],vr[b])
            shared.append(dict(run_id=key,first=left,second=right,shared_points=len(common),equal=1))
    return rows, stages, shared


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out',type=Path,required=True,help='A new output folder')
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    if not __debug__:
        parser.error('Run without -O to enable validation checks.')
    repo=args.repo.resolve()
    initialize(repo)
    specs,overlap=design(repo)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    sim.save(out/'fields.csv',[dict(s,centers=json.dumps(s['centers'])) for s in specs])
    protocol=dict(seed=str(SEED),prior_seed=sim.SEED,design_check=overlap,fields_sha256=sha(out/'fields.csv'),
                  sources=FILES,runner_sha256=sha(__file__),shape=[sim.B]*2,order=sim.ORDER,noise=sim.LEVELS,
                  policies=RULES,adaptive_base_unit="percent",normal=sorted(sim.GOOD),primary_grid="est",
                  second_grid="ref",output_k=[5,10],max_nrmse_pct=1,min_avoidance_pct=50,
                  false_exit="E_out(k)>1% among normal exits, k=10 primary, k=5 also reported",
                  joint="E_out(k)<=1% and A_k>=50%, all 4800 scans per policy",
                  bootstrap="10000 paired stratified draws of 165 layout blocks, seed 614807",
                  system=platform.platform(),python=platform.python_version(),numpy=np.__version__,scipy=sim.scipy.__version__,
                  workers=args.workers,blas_threads=1)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('Fixed protocol',sha(out/'protocol.json'),overlap,flush=True)
    np.random.default_rng(SEED).shuffle(specs)
    rows,stages,shared=[],[],[]
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(repo,)) as pool:
        jobs={pool.submit(run_scene,s):s['field_id'] for s in specs}
        for i,f in enumerate(as_completed(jobs),1):
            try:
                r,h,q=f.result()
            except Exception:
                print('Error while running',jobs[f],flush=True)
                raise
            rows+=r
            stages+=h
            shared+=q
            if i%20==0 or i==1:
                print(f'{i:3d}/300 scenes | {len(rows):5d} scans | {time.monotonic()-start:.1f} s',flush=True)
    assert len(rows)==len(shared)==14400
    assert len({(r['policy'],r['run_id']) for r in rows})==14400
    assert all(sha(repo/p)==h for p,h in FILES.items())
    sim.save(out/'scans.csv',sorted(rows,key=lambda x:(x['policy'],x['run_id'])))
    sim.save(out/'stages.csv',sorted(stages,key=lambda x:(x['policy'],x['run_id'],x['stage'])))
    sim.save(out/'shared.csv',sorted(shared,key=lambda x:(x['first'],x['second'],x['run_id'])))
    print('Passed all blind acquisition checks.',flush=True)


if __name__=='__main__':
    main()
