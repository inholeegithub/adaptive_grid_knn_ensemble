"""Invariants for the regional stopping option."""
import ast
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scan_7stage_retrain as scan


class RegionalTests(unittest.TestCase):
    def test_notebook_definitions(self):
        notebook = json.loads((ROOT/"scan_7stage_retrain.ipynb").read_text())
        nb = [ast.parse("".join(c["source"])) for c in notebook["cells"] if c["cell_type"]=="code"]
        def functions(trees):
            return {f.name:ast.dump(f) for tree in trees for f in tree.body if isinstance(f,ast.FunctionDef)}
        script = functions([ast.parse(Path(scan.__file__).read_text())])
        embedded = functions(nb)
        for name in ("_regional_probes","_relative_bend","_regional_errors","_joint_sample","_stopping_settings"):
            self.assertEqual(script[name],embedded[name])

    def test_coverage_capacity_and_order(self):
        for shape in [(563,563),(111,197),(123,74),(21,24)]:
            mask = np.zeros(shape,bool)
            for stage in (5,6,7):
                self.assertFalse(len(scan._regional_probes(mask,stage,255)))
                q = scan._regional_probes(mask,stage,256)
                self.assertEqual(q.shape,(256,2))
                self.assertFalse(mask[tuple(q.T)].any())
                cells = ((q+1)*16-1)//shape
                np.testing.assert_array_equal(cells,np.indices((16,16)).reshape(2,-1).T)
                np.testing.assert_array_equal(q,scan._regional_probes(mask,stage,256))
                if min(shape)>32:
                    mask[tuple(q.T)] = True
            mask[:shape[0]//16,:shape[1]//16] = True
            self.assertEqual(len(scan._regional_probes(mask,5,1000)),0)

    def test_variance_and_regional_limits(self):
        for dtype in (float,complex):
            z = np.ones(256,dtype=dtype)
            error = np.zeros((16,16),dtype=dtype)
            error[4:8,8:12] = .02 if dtype is float else .012+.016j
            fit = z+error.ravel()
            total,peak = scan._regional_errors(fit,z,0.)
            self.assertAlmostEqual(total,.005)
            self.assertAlmostEqual(peak,.02)
            self.assertGreater(peak,scan.REGION_LIMIT)
            total,peak = scan._regional_errors(fit,z,.01)
            self.assertEqual(total,0.)
            self.assertAlmostEqual(peak,np.sqrt(.0003/.9999))
            self.assertEqual(scan._regional_errors(fit,z,1.),(None,None))
            with self.assertRaises(ValueError):
                scan._regional_errors(fit[:-1],z[:-1],.01)

    def test_noise_band_is_estimated(self):
        grid = scan.ScanGrid((161,241),(0,1),(0,1))
        def read(stage,rc):
            return 1+grid.xy(rc).sum(axis=1)
        for estimated,regional in ((.005,False),(.010,True),(.015,True),(.016,False)):
            with patch.object(scan,"_relative_noise",return_value=estimated):
                run = scan._joint_sample(grid,"real",read,1,4,scan.RBF_MEMBERS,.99,
                                         0,"all",None,None,2048,joint_stopping="adaptive_spatial")
            h=run["history"][-1]
            self.assertTrue(h["validation_pass"])
            self.assertEqual(h["validation_kind"],"regional" if regional else "standard")
            self.assertEqual(h["validation_n"],256 if regional else 168)
            self.assertEqual(run["mask"].sum(),run["n_measured"])
            sites=run["history"][0]["new_coords"]
            rms=np.sqrt(np.mean(read(1,sites)**2))
            self.assertAlmostEqual(h["validation_sigma"],min(estimated,.01)*rms if regional else 0.)

    def test_no_approval_with_incomplete_coverage(self):
        grid = scan.ScanGrid((161,241),(0,1),(0,1))
        def read(stage,rc):
            return 1+grid.xy(rc).sum(axis=1)
        with patch.object(scan,"_relative_noise",return_value=.01):
            run=scan._joint_sample(grid,"real",read,1,4,scan.RBF_MEMBERS,.99,
                                   0,"all",None,None,256,joint_stopping="adaptive_spatial")
        self.assertIs(run["history"][1]["validation_pass"],False)
        self.assertEqual(run["validation_n"],0)
        self.assertNotIn(run["stop_reason"],["confirmed","stable","noise confirmed"])

    def test_default_and_legacy_rules(self):
        self.assertEqual(scan.JOINT_STOPPING,"low_noise_only")
        self.assertEqual(scan._stopping_settings("baseline",None)[0],"baseline")
        for kind,base in (("real",.0075),("complex",.003)):
            self.assertEqual(scan._stopping_settings("adaptive_spatial",None,kind)[1],base)
            self.assertEqual(scan._stopping_settings("adaptive",None,kind)[1],base)
            self.assertEqual(scan._stopping_settings("adaptive_spatial",.002,kind)[1],.002)
            with self.assertRaises(ValueError):
                scan._stopping_settings("adaptive_spatial",.011,kind)


if __name__=="__main__":
    unittest.main()
