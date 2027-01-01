"""Independent map and spectrum formulas, stratified replays and reconciliation with blind records."""
from pathlib import Path
from functools import partial
from unittest.mock import patch
import argparse
import csv
import itertools
import math
import json
import validate as v

REPLAY_SEED = 743268
VERIFY_SHA = '4b8f2976d0e6471e10186571bb0a95fd44b939d6fc75ebdbb25343008db69bb6'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def replay(repo,out):
    v.initialize(repo)
    assert v.sha(repo/'results_generalization/verify.py')==VERIFY_SHA
    import verify as independent
    assert v.sha(independent.__file__)==VERIFY_SHA
    specs,overlap=v.design(repo)
    raw=out/'raw'
    protocol=json.loads((raw/'protocol.json').read_text())
    assert v.sha(v.__file__)==protocol['runner_sha256']
    assert v.sha(raw/'fields.csv')==protocol['fields_sha256']
    assert overlap==protocol['design_check'] and str(v.SEED)==protocol['seed']
    b,np=v.sim,v.np
    n=b.B
    g=b.M.ScanGrid((n,n),(0.,1.),(0.,1.),regression_scaling='isotropic')
    h=np.outer(np.hanning(n),np.hanning(n))
    j=np.minimum(np.arange(n),n-np.arange(n))**2
    idx=j[:,None]+j[None,:]
    maps={}
    for p,kind in itertools.product(specs,('real','complex')):
        ref=independent.truth(p,kind,n)
        f=independent.frequency(ref,h,idx)
        rms=np.sqrt(np.mean(abs(ref)**2))
        maps[p['field_id'],kind]=dict(field_id=p['field_id'],kind=kind,f_star=f,signal_rms=rms)
    b.save(out/'map_check.csv',list(maps.values()))
    print('Reconstructed 600 maps by direct formulas.',flush=True)
    rng=np.random.default_rng(REPLAY_SEED)
    repeats=[]
    for band,kind,model,level in itertools.product(b.BANDS,('real','complex'),(1,2),b.LEVELS):
        pool=[p for p in specs if p['band']==band]
        p=pool[int(rng.integers(len(pool)))]
        for label,arg in v.RULES.items():
            rule='baseline' if label=='baseline' else 'adaptive'
            base=.003 if label=='baseline' else float(arg)/100
            method=partial(v.bench.core,joint_stopping=rule,adaptive_tolerance=base)
            with patch.object(b.M,'_joint_sample',method):
                row,history,predict,sites,obs=b.blind(p,kind,model,level,g,b.noise(p,kind,g.shape),b.rms_calibration(p,g.x))
            r=dict(policy=label,**{k:row[k] for k in ('run_id','measured','stop','stage','route_sha256','readings_sha256')})
            for tag,freq in [('est',row['f_hat']),('ref',maps[p['field_id'],kind]['f_star'])]:
                for k in [5,10]:
                    side=1+math.ceil(2*k*freq)
                    target=independent.truth(p,kind,side)
                    z=predict((side,side))
                    r[f'{tag}{k}_E_pct']=100*math.sqrt(np.sum(abs(z-target)**2)/np.sum(abs(target)**2))
            repeats.append(r)
    b.save(out/'replays.csv',repeats)
    print('Recorded 144 stratified replays.',flush=True)


def reconcile(out):
    raw=out/'raw'
    lines=[]
    data=read(raw/'scans.csv')
    index={(r['policy'],r['run_id']):r for r in data}
    maps={(p['field_id'],p['kind']):p for p in read(out/'map_check.csv')}
    assert len(maps)==600 and len(index)==len(data)==14400
    for row in data:
        ref=maps[row['field_id'],row['kind']]
        assert abs(float(ref['f_star'])-float(row['f_star']))<1e-10
        assert abs(float(ref['signal_rms'])-float(row['signal_rms']))<1e-12
        ratio=0. if row['snr']=='clean' else 10**(-float(row['snr'])/20)
        assert abs(float(row['noise_rms'])-ratio*float(ref['signal_rms']))<1e-12
    lines.append('All 600 clean maps, RMS levels, squared-radius FFT bandwidths and 14,400 noise scales verified.')
    seen=set()
    worst=0.
    for d in read(out/'replays.csv'):
        r=index[d['policy'],d['run_id']]
        for k in ('stop','stage','route_sha256','readings_sha256','measured'):
            assert d[k]==r[k],(k,d['run_id'],d['policy'],d[k],r[k])
        seen.add((d['policy'],r['band'],r['kind'],r['model'],r['snr']))
        for key in ('est5_E_pct','est10_E_pct','ref5_E_pct','ref10_E_pct'):
            error=abs(float(d[key])-float(r[key]))
            worst=max(worst,error)
            assert math.isclose(float(d[key]),float(r[key]),rel_tol=5e-9,abs_tol=1e-7)
    assert len(seen)==144
    lines.append(f'Replay seed {REPLAY_SEED}. All 144 routes, readings and terminations matched.')
    lines.append(f'576 grid errors independently recomputed. Largest absolute difference {worst:.6g} percentage points.')
    paired=read(raw/'shared.csv')
    assert len(paired)==14400 and all(r['equal']=='1' for r in paired)
    lines.append(f"Matched readings at {sum(int(r['shared_points']) for r in paired):,} pairwise shared sites including repetitions across conditions.")
    for s in read(out/'summary.csv'):
        subset=[r for r in data if r['policy']==s['policy']]
        assert len(subset)==4800
        assert sum(int(r['callback_reads']) for r in subset)==int(s['total_points'])
        normal=[r for r in subset if r['stop'] in ('stable','confirmed','noise confirmed')]
        assert len(normal)==int(s['normal_n'])
        for k in ('5','10'):
            error='est'+k+'_E_pct'
            size='est'+k+'_side'
            passed=sum(2*int(r['measured'])<=int(r[size])**2 and float(r[error])<=1 for r in subset)
            missed=sum(float(r[error])>1 for r in normal)
            assert passed==int(s['joint'+k+'_n']) and missed==int(s['false_exit'+k+'_n'])
    lines.append('Reconciled normal exits, false exits, total measured points and joint successes with callback records for all three policies.')
    text='\n'.join(lines)+'\n'
    (out/'verification.txt').write_text(text,encoding='utf-8')
    print(text,end='')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--mode',choices=['replay','compare','both'],default='both')
    a=parser.parse_args()
    if not __debug__:
        parser.error('Enable assertions during audit.')
    if a.mode!='compare':
        replay(a.repo.resolve(),a.out)
    if a.mode!='replay':
        reconcile(a.out)
