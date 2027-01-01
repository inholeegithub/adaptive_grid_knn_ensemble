"""Replay selected full scenes using the notebook cells with only JOINT_STOPPING changed."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch
import rerun
import test_defaults


def record(repo,out):
    sys.path.insert(0,str(repo/'results_generalization'))
    import blind_scan as b
    nb=test_defaults.notebook_module()
    b.M=nb
    assert nb.ADAPTIVE_TOLERANCE is None
    selected={'F057','F091','F153','F274','H049','H076','H146','H247'}
    rows=[]
    for cohort,scenes in rerun.load_fields(repo).items():
        for scene in scenes:
            if scene['field_id'] not in selected:
                continue
            for rule in rerun.POLICIES:
                with patch.object(nb,'JOINT_STOPPING',rule):
                    cases,stages=b.run_field(scene)
                for h in stages:
                    if h['stage']==1:
                        assert h['new']==81
                for case in cases:
                    keys=('run_id','measured','stage','stop','method','route_sha256','readings_sha256',
                          'est5_E_pct','est10_E_pct','est5_A_pct','est10_A_pct')
                    rows.append(dict(cohort=cohort,policy=rule,**{k:case[k] for k in keys}))
            print(scene['field_id'],len(rows),'notebook scans',flush=True)
    assert len(rows)==len(selected)*32
    b.save(out/'notebook_replay.csv',rows)


def compare(out):
    import pandas as pd
    import numpy as np
    def read(f):
        return pd.read_csv(f,float_precision='round_trip',encoding='utf-8-sig').set_index(['cohort','policy','run_id'])
    records=pd.concat([read(out/'raw'/f'{group}.csv') for group in rerun.FIELDS])
    nb=read(out/'notebook_replay.csv')
    assert nb.index.is_unique and records.index.is_unique and len(nb)==256
    live=records.loc[nb.index]
    for key in ['measured','stage','stop','method','route_sha256','readings_sha256']:
        assert live[key].eq(nb[key]).all(),key
    delta=(nb[['est5_E_pct','est10_E_pct','est5_A_pct','est10_A_pct']]-live[[
        'est5_E_pct','est10_E_pct','est5_A_pct','est10_A_pct']]).abs()
    assert np.isfinite(delta.to_numpy()).all()
    assert np.allclose(delta.to_numpy(),0.,rtol=0,atol=1.e-7)
    print('All 256 notebook scans matched the Python routes, readings and stops.')
    print('Max absolute differences in percentage points',delta.max().to_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--mode',choices=['both','record','compare'],default='both')
    args=p.parse_args()
    if not __debug__:
        p.error('Keep validation assertions enabled.')
    if args.mode!='compare':
        record(args.repo.resolve(),args.out)
    if args.mode!='record':
        compare(args.out)
