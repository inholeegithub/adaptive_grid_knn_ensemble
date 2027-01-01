"""Exercise the live notebook definitions, program entry points and CSV output."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

os.environ['MPLBACKEND']='Agg'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import scan_7stage_retrain as script
import numpy as np


def notebook_module():
    path=ROOT/'scan_7stage_retrain.ipynb'
    cells=json.loads(path.read_text())['cells']
    module=types.ModuleType('joint_scan_notebook_test')
    sys.modules[module.__name__]=module
    for i,c in enumerate(cells):
        if c['cell_type']!='code':
            continue
        code=''.join(c['source'])
        if 'report = run_configured()' in code:
            break
        exec(compile(code,f'{path.name}:{i}','exec'),module.__dict__)
    return module


class Defaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb=notebook_module()

    def test_selection_and_overrides(self):
        for m in (script,self.nb):
            self.assertIsNone(m.ADAPTIVE_TOLERANCE)
            self.assertEqual(m.JOINT_STOPPING,'low_noise_only')
            self.assertEqual(m.LOW_NOISE_THRESHOLD_BY_TYPE, {'real': .004, 'complex': .005})
            for kind,expected in [('real',.0075),('complex',.003),('real',.0075)]:
                self.assertEqual(m._stopping_settings('adaptive',None,kind),('adaptive',expected))
                self.assertEqual(m._stopping_settings('adaptive',.005,kind),('adaptive',.005))
                with patch.object(m,'ADAPTIVE_TOLERANCE',.004):
                    self.assertEqual(m._stopping_settings('adaptive',None,kind),('adaptive',.004))
                    self.assertEqual(m._stopping_settings('adaptive',.002,kind),('adaptive',.002))
                with patch.dict(m.ADAPTIVE_TOLERANCE_BY_TYPE,{kind:.013}):
                    with self.assertRaises(ValueError):
                        m._stopping_settings('adaptive',None,kind)
                for invalid in [0,True,-.01,np.nan,np.inf,.011]:
                    with self.assertRaises(ValueError):
                        m._stopping_settings('adaptive',invalid,kind)

    def test_notebook_and_script_with_and_without_reference(self):
        for kind,base in [('real',.0075),('complex',.003)]:
            def sensor(x,y):
                return 1+x+2*y if kind=='real' else 1+x+2*y+1j*(x-y)
            for model in (1,2):
                reference=None
                for m in (script,self.nb):
                    with contextlib.redirect_stdout(io.StringIO()),patch.object(m,'JOINT_STOPPING','adaptive'):
                        report=m.run_configured(scan_mode=0,option=13,shape=(161,241),value_type=kind,
                            regression_model=model,functions={13:{'measure':sensor,'truth':sensor}},
                            compare_refit=False,verbose=True,scan_order=1)
                    both=[item[-1] for item in m.iter_scans(report['experiments'])]
                    self.assertEqual(len(both),2)
                    self.assertEqual({item['has_ground_truth'] for item in both},{True,False})
                    for item in both:
                        self.assertEqual(item['adaptive_tolerance'],base)
                        self.assertAlmostEqual(item['prediction_tolerance'],base)
                        self.assertTrue(item['history'][-1]['validation_pass'])
                        if reference is None:
                            reference=item
                        np.testing.assert_array_equal(item['coords'],reference['coords'])
                        np.testing.assert_allclose(item['accelerated_final'],reference['accelerated_final'])
                    for name in ('stage_log','comparison'):
                        self.assertGreater(len(report[name]),0)
                        self.assertTrue(all(r['adaptive_tolerance']==base for r in report[name]))

    def test_default_with_and_without_reference(self):
        for kind,cutoff in (("real",.004),("complex",.005)):
            def sensor(x,y):
                return 1+x+2*y if kind=="real" else 1+x+2*y+1j*(x-y)
            for model in (1,2):
                reference=None
                for m in (script,self.nb):
                    with contextlib.redirect_stdout(io.StringIO()):
                        report=m.run_configured(scan_mode=0,option=13,shape=(161,241),value_type=kind,
                            regression_model=model,functions={13:{"measure":sensor,"truth":sensor}},
                            compare_refit=False,verbose=True,scan_order=1)
                    scans=[item[-1] for item in m.iter_scans(report["experiments"])]
                    self.assertEqual({r["has_ground_truth"] for r in scans},{False,True})
                    for item in scans+report["comparison"]+report["stage_log"]:
                        self.assertEqual(item["requested_joint_stopping"],"low_noise_only")
                        self.assertEqual(item["low_noise_threshold"],cutoff)
                        expected="low_noise_only" if item.get("stage")==1 else "adaptive_spatial"
                        self.assertEqual(item["joint_stopping"],expected)
                    for item in scans:
                        if reference is None:
                            reference=item
                        np.testing.assert_array_equal(item["coords"],reference["coords"])
                        np.testing.assert_allclose(item["accelerated_final"],reference["accelerated_final"])

    def test_command_line(self):
        for kind,override,base in [('real',None,.0075),('complex',None,.003),('real',.004,.004)]:
            with tempfile.TemporaryDirectory() as tmp:
                dest=Path(tmp)
                args=[sys.executable,'-B',str(ROOT/'scan_7stage_retrain.py'),
                      '--scan-mode','2','--option','5','--value-type',kind,'--shape','161','161',
                      '--model','1','--output',str(dest),'--no-plots','--no-compare-refit']
                if override is not None:
                    args+=['--joint-stopping','adaptive','--adaptive-tolerance',str(override)]
                r=subprocess.run(args,text=True,capture_output=True,timeout=100)
                self.assertEqual(r.returncode,0,r.stdout+r.stderr)
                self.assertIn(f'Adaptive base {base*100:.4g}%',r.stdout)
                for file in ('comparison.csv','stages.csv'):
                    with (dest/file).open(encoding='utf-8-sig') as f:
                        data=list(csv.DictReader(f))
                    self.assertTrue(data)
                    if override is None:
                        threshold=.004 if kind=='real' else .005
                        self.assertEqual(data[-1]['requested_joint_stopping'],'low_noise_only')
                        self.assertEqual(float(data[-1]['low_noise_threshold']),threshold)
                        self.assertIn(data[-1]['joint_stopping'],('adaptive','adaptive_spatial'))
                        self.assertIn(f'Noise cutoff {threshold*100:.2f}%',r.stdout)
                    else:
                        self.assertEqual(data[-1]['joint_stopping'],'adaptive')
                        self.assertEqual(data[-1]['low_noise_threshold'],'')
                    self.assertTrue(all(float(x['adaptive_tolerance'])==base for x in data))
                    self.assertTrue(base<=float(data[-1]['prediction_tolerance'])<=.01)


if __name__=='__main__':
    unittest.main(verbosity=2)
