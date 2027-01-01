"""Mechanism checks only. Forced noise estimates never enter either statistical sample."""
import argparse
from pathlib import Path
from unittest.mock import patch
import json
import run_holdout as trial
import numpy as np


def check(repo, out):
    trial.setup(repo)
    p=json.loads((out/"raw"/"fields.json").read_text())[75]
    sim, m=trial.sim,trial.m
    protocol=json.loads((out/"raw"/"protocol.json").read_text())
    assert sim.sha(trial.conditional_code(m).encode())==protocol["conditional_sha256"]
    assert p["field_id"]=="V076"
    grid=m.ScanGrid((sim.B,sim.B),(0.,1.),(0.,1.),regression_scaling="isotropic")
    rms=sim.rms_calibration(p,grid.x)
    core=m._joint_sample
    estimates=(("below",np.nextafter(.005,0.),"adaptive_spatial"),
               ("equal",.005,"adaptive_spatial"),
               ("above",np.nextafter(.005,1.),"adaptive"),
               ("unavailable",None,"adaptive"))
    checks=[]
    for mode in ("real","complex"):
        dev=sim.noise(p,mode,grid.shape)
        for name,value,reference in estimates:
            def run(func,rule):
                def acquire(*args,**kwargs):
                    sc=func(*args,**kwargs,joint_stopping=rule)
                    assert sc["joint_stopping"]==reference
                    assert sc["history"][1]["estimated_noise_ratio"]==value
                    return sc
                with patch.object(m,"_relative_noise",return_value=value),patch.object(m,"_joint_sample",acquire):
                    return sim.blind(p,mode,1,trial.BOUNDARY,grid,dev,rms)[0]
            row=run(trial.conditional,"adaptive_spatial")
            parent=run(core,reference)
            assert all(row[key]==parent[key] for key in ("stage","measured","stop","route_sha256","readings_sha256"))
            checks.append(dict(mode=mode,forced_case=name,forced_estimate=None if value is None else float(value),
                               selected=reference,stage=row["stage"],measured=row["measured"],
                               stop=row["stop"],routes_and_readings_equal=True))
    assert len(checks)==8
    (out/"cutoff_test.json").write_text(json.dumps(checks,indent=2)+"\n")
    print("8 policy checks matched the expected parent, including equality and missing input.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=trial.HERE)
    parser.add_argument("--repo",type=Path,default=trial.HERE.parent)
    args=parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    check(args.repo.resolve(),args.out.resolve())
