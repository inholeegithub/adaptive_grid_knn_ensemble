"""Execute notebook definitions and compare acquisition and reconstruction under common settings."""
import os,sys,random,csv,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import builtin as b
sys.path.insert(0,str(Path(os.environ['SCAN_SRC'])/'results_adaptive_by_type'))
from test_defaults import notebook_module as notebook
def start():
    b.app=notebook()
    assert b.app._scan_order_code(b.app.SCAN_ORDER,full_grid=b.app.RASTER_SCAN)==1 and b.app.JOINT_STOPPING=='low_noise_only' and not b.app.ADAPTIVE_STAGE3_GRID
def run(task):
    return b.run(task)[0]
if __name__=='__main__':
    jobs=[(*j,'square',policy) for j in b.jobs for policy in ('rings','paper','adaptive')]
    random.Random(342).shuffle(jobs)
    with ProcessPoolExecutor(3,initializer=start) as ex, open('square/notebook.csv','w',newline='') as f:
        for i,r in enumerate(ex.map(run,jobs)):
            if not i:
                w=csv.DictWriter(f,fieldnames=list(r));w.writeheader()
            w.writerow(r)
    import pandas as pd
    k=['case','kind','model','policy']
    s=pd.read_csv('square/runs.csv').set_index(k); n=pd.read_csv('square/notebook.csv').set_index(k)
    s=s.loc[n.index]
    assert len(n)==144
    keys=['route','readings','stage','stop','A5','A10']
    assert n[keys].eq(s[keys]).all().all()
    print('matches',n[keys].eq(s[keys]).sum().to_dict())
    print('largest E gap', (n[['E5','E10']]-s[['E5','E10']]).abs().max().to_dict())
