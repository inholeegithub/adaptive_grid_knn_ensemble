import os,sys,json,importlib,types
import numpy as np, scipy, scipy.linalg as sla
from pathlib import Path
from unittest.mock import patch
import threadpoolctl, platform
if 'NO_PLOTS' in os.environ:
    sys.modules['matplotlib']=types.ModuleType('matplotlib')
    sys.modules['matplotlib.pyplot']=types.ModuleType('matplotlib.pyplot')
    sys.modules['matplotlib.pyplot'].rcParams={}
s=importlib.import_module(os.getenv('MODULE','scan_7stage_retrain'))
name=sys.argv[1]
out=Path(name)
out.mkdir(exist_ok=False,parents=True)
td=threadpoolctl.threadpool_info()
print(name,s.__name__,platform.platform(),platform.python_version(),np.__version__,scipy.__version__,[(t['internal_api'],t['version'],t['num_threads']) for t in td],flush=True)
out.joinpath('info.json').write_text(json.dumps(dict(lib=td,platform=platform.platform(),version=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,module=s.__name__),indent=2))
def study(n,m):
    g=s.ScanGrid(s.k20_shape(n,'complex'),(0,1),(0,1))
    read,_=s.make_reader(g,n,'complex',settings=s.antenna_settings())
    case=str(n)+'_'+str(m)
    d=dict()
    qr=sla.qr
    batches=[]
    def track(block,*a,**kw):
        res=qr(block,*a,**kw)
        if kw.get('pivoting') and sys._getframe(1).f_code.co_name=='_joint_sample':
            l=sys._getframe(1).f_locals
            for key in ('x','y','rows','rest','rank','rank_est','transpose','density','stage','bend'):
                d[key]=l[key]
            d['block']=block.copy()
            d['diag']=abs(res[1].diagonal())
            d['piv']=res[2].copy()
        return res
    def acquire(stage,rc):
        batches.append((stage,len(rc)))
        return read(*g.xy(rc).T)
    point=s.PhaseKNNEnsemble.predict_points
    def probe(self,rc,**kw):
        vals=point(self,rc,**kw)
        if rc.shape==(120,2):
            d['pool']=rc.copy()
            d['var']=vals[1].copy()
            d['phase']=np.array(self.info['parameters'])
        return vals
    with patch.object(sla,'qr',track),patch.object(s.PhaseKNNEnsemble,'predict_points',probe):
        v=s._joint_sample(g,'complex',acquire,m,4,s.RBF_MEMBERS,.99,0,"all",None,None,2048)
    def pts(a):
        return set(map(tuple,a))
    def mesh(yy,xx):
        return pts(s._mesh(xx,yy) if d['transpose'] else s._mesh(yy,xx))
    k=d['rank']
    keep=np.sort(d['piv'][:k])
    rows=mesh(d['y'][d['rows']],d['x'])
    cols=mesh(d['y'][d['rest']],d['x'][keep])
    cross=rows|cols
    hh=v["history"]
    assert len(hh)==4 and d['stage']==3
    early=pts(v['coords'][:hh[1]['cum_measured']])
    assert len(early)==153 and len(cross)==k*(len(d['y'])+len(d['x'])-k) and len(cross|early)+80==v['n_measured']
    assert (cross|early)<=pts(v['coords'][:v['n_measured']-80])
    sv=np.linalg.svd(d['block'],compute_uv=False)
    row=dict(case=n,model=m,shape=d['block'].shape,rank_est=int(d['rank_est']),transpose=bool(d['transpose']),rank=int(k),batches=batches,rows=d['rows'].tolist(),keep=keep.tolist(),cross=len(cross),overlap=len(cross&early),row_overlap=len(rows&early),col_overlap=len(cols&early),count=int(v['n_measured']),stages=[int(h['cum_measured']) for h in hh],freq=[float(h['stage_fmax']) for h in hh],sv=(sv/sv[0]).tolist(),diag=(d['diag']/d['diag'][0]).tolist(),method=hh[-1]['method'],stop=v['stop_reason'])
    if 'BASE' in os.environ:
        with np.load(Path(os.environ['BASE'])/'with_ground_truth'/f'case_{n:02d}'/('complex_Multi-'+('KNN' if m==1 else 'RBF')+'.npz')) as old:
            row['identical']=bool(np.array_equal(old['coords'],v['coords']))
    print(n,m,row['count'],row['shape'],row['transpose'],row['batches'],'|',len(cross),'-',len(cross&early),'(',len(rows&early),len(cols&early),')','keep',keep,'match',row.get('identical','-'),flush=True)
    (out/(case+'.json')).write_text(json.dumps(row,indent=2))
    np.savez(out/(case+'.npz'),**d,coords=v['coords'],prior=np.array(sorted(early)),rcross=np.array(sorted(cross)),both=np.array(sorted(cross&early)),pred=v['accelerated_final'])
print('CPU features', {k:v for k,v in np._core._multiarray_umath.__cpu_features__.items() if v} if hasattr(np,'_core') else '',flush=True)
for n in (10,11):
    for m in (1,2): study(n,m)
