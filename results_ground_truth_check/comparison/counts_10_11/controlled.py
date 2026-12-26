import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np,scipy.linalg as sla
import scan_7stage_retrain as s
import json
p=Path(__file__).resolve().parent
refs=json.loads((p/'inputs.json').read_text())
def test(n,m,swap_neighbors,swap_keep):
    grid=s.ScanGrid(s.k20_shape(n,'complex'),(0,1),(0,1))
    read,_=s.make_reader(grid,n,'complex',settings=s.antenna_settings())
    def acquire(stage,rc): return read(*grid.xy(rc).T)
    name=f'{n}_{m}.npz'
    linux={k:np.array(v) for k,v in refs['Linux_Haswell'][name].items()}
    apple={k:np.array(v) for k,v in refs['macOS_arm64'][name].items()}
    qr=sla.qr
    point=s.PhaseKNNEnsemble.predict_points
    def piv(x,*args,**kwargs):
        res=qr(x,*args,**kwargs)
        if swap_keep and kwargs.get('pivoting') and sys._getframe(1).f_code.co_name=='_joint_sample':
            return res[0],res[1],linux['piv']
        return res
    def knn(self,rc,**kw):
        z=point(self,rc,**kw)
        if swap_neighbors and rc.shape==(120,2):
            assert np.array_equal(rc,apple['pool']) and np.array_equal(rc,linux['pool'])
            import itertools
            for index in (15,17):
                estimates=[]
                for j,model in enumerate(self.models):
                    points=model['tree'].data
                    ds=np.linalg.norm(points-rc[index],axis=1)
                    typical=model['tree'].query(rc[index],k=model['k'])[1]
                    radius=ds[typical[-1]]
                    strict=list(np.where(ds<radius)[0])
                    tied=list(np.where(ds==radius)[0])
                    options=[]
                    for tail in itertools.combinations(tied,model['k']-len(strict)):
                        subset=np.array(strict+list(tail))
                        w=(ds[subset].min()/ds[subset])**model['power']
                        pred=(model['values'][subset]*(w/w.sum())).sum()
                        es=set(typical)-set(subset)
                        new=set(subset)-set(typical)
                        options.append((pred, (j+1,points[list(es)].astype(int).tolist(),points[list(new)].astype(int).tolist()) if es else None))
                    estimates.append(options)
                feasible=[]
                for seq in itertools.product(*estimates):
                    var=np.var([p[0] for p in seq])
                    if abs(var-linux['var'][index])<1e-16:
                        feasible.append((var,[p[1] for p in seq if p[1]]))
                print('Matching tie choices',index,feasible)
                assert len(feasible)==1
                z[1][index]=feasible[0][0]
        return z
    with patch.object(sla,'qr',piv),patch.object(s.PhaseKNNEnsemble,'predict_points',knn):
        v=s._joint_sample(grid,'complex',acquire,m,4,s.RBF_MEMBERS,.99,0,'all',None,None,2048)
    assert len(v['history'])==4 and v['stop_reason']=='confirmed'
    return v['n_measured'],v['history'][2]['cum_measured']
out=[]
for n in (10,11):
    for m in (1,2):
        for neigh in ([False,True] if n==10 and m==1 else [False]):
            for choice in (False,True):
                total,st3=test(n,m,neigh,choice)
                print(n,m,neigh,choice,st3,total)
                out.append(dict(case=n,model=s.MODEL_NAMES[m],replace_tied_neighbors=neigh,replace_pivot_columns=choice,stage3=st3,total=total))
import csv
with (p/'controlled.csv').open(encoding='utf-8-sig') as f:
    expect=list(csv.DictReader(f))
assert [{k:str(v) for k,v in row.items()} for row in out]==expect
print('All controlled counts agree.')
