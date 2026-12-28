"""Follow the two independently observed sparse vectors for real case 4, Multi-RBF."""
from run_scans import *
def trace(folder):
    with np.load(folder/'case_04/real_Multi-RBF.npz',allow_pickle=False) as z:
        values=dict(zip(map(tuple,z['coords']),z['measured_values']))
        saved=z['accelerated_k10']
        grid=s.ScanGrid(z['mask'].shape, z['x'][[0,-1]], z['y'][[0,-1]])
    calls=[]
    inverses=[]
    original=np.linalg.pinv
    def measured(stage,rc):
        return np.asarray([values[tuple(ij)] for ij in rc])
    def pinv(a,*args,**kwargs):
        v=original(a,*args,**kwargs)
        inverses.append((a.copy(),v.copy()))
        return v
    surface=s._surface
    def record(axes,v,degree,*a,**kw):
        if degree==13 and (a and a[0]):
            calls.append(v.copy())
        return surface(axes,v,degree,*a,**kw)
    with patch.object(s,'_surface',record),patch.object(np.linalg,'pinv',pinv):
        x=s._joint_sample(grid,'real',measured,2,4,s.RBF_MEMBERS,.99,0,'all',None,None,2048)
    pred=x['joint_surface'](saved.shape)
    assert np.array_equal(saved,pred)
    assert len(inverses)==2 and len(calls)==1 and x['joint_method']=='cross spline 13 power'
    return np.array(list(values.values())),*inverses[-1],calls[-1],pred
def main(root):
    left=trace(root/FOLDERS[1])
    right=trace(root/FOLDERS[2])
    out=[]
    for name,a,b in zip(('sampled_values','W_squared_data','W_pseudoinverse','completed_power_grid','output_field'),left,right):
        print(name,a.shape,np.max(np.abs(a-b)),s._relative_error(b,a))
        out.append(dict(quantity=name,shape='x'.join(map(str,a.shape)),max_abs_delta=float(np.max(np.abs(a-b))),relative_l2_delta=s._relative_error(b,a)))
    for mode,x in enumerate((left,right),1):
        D=np.linalg.svd(x[1],compute_uv=False)
        kept=D[D>1e-11*D[0]]
        print(len(D),len(kept),kept[0]/kept[-1])
        out[1][FOLDERS[mode]+'_retained_singular_values']=len(kept)
        out[1][FOLDERS[mode]+'_ratio_largest_to_smallest_kept']=float(kept[0]/kept[-1])
    save_json(root/'comparison/case_04_sensitivity.json',out)
if __name__=='__main__': main(Path(sys.argv[1]))
