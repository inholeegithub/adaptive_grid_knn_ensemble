"""Acquisition and stopping tests independent of the 300-scene diagnostic."""
import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import scan_7stage_retrain as scan


class StoppingTests(unittest.TestCase):
    def test_notebook_matches_script(self):
        path = Path(scan.__file__)
        notebook = json.loads(path.with_suffix(".ipynb").read_text())
        cells = [ast.parse("".join(c["source"])) for c in notebook["cells"] if c["cell_type"] == "code"]
        def definitions(parts):
            return {node.name: ast.dump(node) for part in parts for node in part.body
                    if isinstance(node, ast.FunctionDef)}
        script = definitions([ast.parse(path.read_text())])
        code = definitions(cells)
        for name in ("_low_noise_threshold", "_stopping_settings", "_calibration_lines", "_relative_noise", "_independent_probes",
                     "_joint_sample", "_joint_detail", "_run_numbered", "run_all", "run_selected",
                     "run_models", "run_configured", "stage_rows", "comparison_rows", "_save_arrays"):
            self.assertEqual(script[name], code[name])
        for item in ("JOINT_STOPPING", "LOW_NOISE_THRESHOLD_BY_TYPE", "ADAPTIVE_TOLERANCE_BY_TYPE", "ADAPTIVE_TOLERANCE"):
            node, = [n for n in cells[0].body if isinstance(n, ast.Assign) and n.targets[0].id == item]
            self.assertEqual(ast.literal_eval(node.value), getattr(scan, item))

    def test_type_specific_switch_at_stage_two(self):
        self.assertEqual(scan.JOINT_STOPPING, "low_noise_only")
        grid = scan.ScanGrid((161, 181), (0, 1), (0, 1))
        for kind, cutoff in (("real", .004), ("complex", .005)):
            def measure(stage, rc):
                x, y = grid.xy(rc).T
                return 1+x+y if kind == "real" else 1+x+y+1j*(x-y)
            args = (grid, kind, measure, 1, 4, scan.RBF_MEMBERS, .99, 1, "all", None, None, 2048)
            for estimate, expected in ((np.nextafter(cutoff, 0.), "adaptive_spatial"),
                                       (cutoff, "adaptive_spatial"),
                                       (np.nextafter(cutoff, 1.), "adaptive"),
                                       (None, "adaptive"), (np.nan, "adaptive")):
                with self.subTest(kind=kind, estimate=estimate):
                    with patch.object(scan, "_relative_noise", return_value=estimate) as estimator:
                        actual = scan._joint_sample(*args)
                        self.assertEqual(estimator.call_count, 1)
                        reference = scan._joint_sample(*args, joint_stopping=expected)
                    self.assertEqual(actual["requested_joint_stopping"], "low_noise_only")
                    self.assertEqual(actual["low_noise_threshold"], cutoff)
                    self.assertEqual(actual["joint_stopping"], expected)
                    self.assertEqual(actual["history"][0]["joint_stopping"], "low_noise_only")
                    self.assertTrue(all(h["joint_stopping"] == expected for h in actual["history"][1:]))
                    self.assertIsNone(reference["low_noise_threshold"])
                    np.testing.assert_array_equal(actual["coords"], reference["coords"])
                    self.assertEqual(actual["stop_reason"], reference["stop_reason"])
                    if estimate is None or not np.isfinite(estimate):
                        self.assertIsNone(actual["estimated_noise_ratio"])
                        self.assertEqual(actual["validation_n"], 0)
                        self.assertNotIn(actual["stop_reason"], ("stable", "confirmed", "noise confirmed"))

    def test_cutoff_and_prediction_tolerance_are_independent(self):
        grid = scan.ScanGrid((161, 181), (0, 1), (0, 1))
        def measure(stage, rc):
            return 1 + grid.xy(rc).sum(axis=1)
        args = (grid, "real", measure, 2, 4, scan.RBF_MEMBERS, .99, 1, "all", None, None, 2048)
        with patch.object(scan, "_relative_noise", return_value=.0045):
            automatic = scan._joint_sample(*args, adaptive_tolerance=.002)
            self.assertEqual(automatic["joint_stopping"], "adaptive")
            with patch.dict(scan.LOW_NOISE_THRESHOLD_BY_TYPE, real=.0045):
                switched = scan._joint_sample(*args, adaptive_tolerance=.002)
                self.assertEqual(switched["joint_stopping"], "adaptive_spatial")
                self.assertEqual(switched["adaptive_tolerance"], .002)
                self.assertEqual(switched["prediction_tolerance"], automatic["prediction_tolerance"])
        for value in (True, None, -.1, np.nan, np.inf, .1j):
            with patch.dict(scan.LOW_NOISE_THRESHOLD_BY_TYPE, real=value):
                with self.assertRaisesRegex(ValueError, "LOW_NOISE_THRESHOLD_BY_TYPE"):
                    scan._joint_sample(*args)

    def test_estimator_and_calibration(self):
        rng = np.random.default_rng(117)
        for complex_data in (False, True):
            pilot = np.ones(81, dtype=complex if complex_data else float)
            samples = rng.standard_normal((4, 20000))
            if complex_data:
                samples = (samples+1j*rng.standard_normal(samples.shape))/np.sqrt(2.)
            self.assertAlmostEqual(scan._relative_noise(1+.01*samples, pilot), .01, delta=.0003)
            self.assertEqual(scan._relative_noise([np.arange(33.)**3], pilot), 0.)
            self.assertIsNone(scan._relative_noise([np.ones(33)], pilot*0))

    def test_independent_positions(self):
        grid = scan.ScanGrid((161, 241), (-10., 6.), (4., 13.))
        mask = np.zeros(grid.shape, bool)
        mask[::9, ::9] = True
        for room in (0, 23, 24, 48, 83, 167, 168, 500):
            q = scan._independent_probes(grid, mask, 3, room)
            self.assertLessEqual(len(q), room)
            self.assertEqual(len(np.unique(q,axis=0)),len(q))
            self.assertFalse(mask[tuple(q.T)].any())
            np.testing.assert_array_equal(q, scan._independent_probes(grid, mask, 3, room))
        self.assertEqual(len(q), 168)
        uv = grid.unit_rc(q)
        self.assertTrue((np.min(np.minimum(uv[144:], 1.-uv[144:]),axis=1) <= .05).all())
        mask[tuple(q.T)] = True
        new = scan._independent_probes(grid, mask, 4, 168)
        self.assertFalse(mask[tuple(new.T)].any())

    def test_blind_and_known_match(self):
        for kind, model in (("real", 1), ("complex", 2)):
            calls = []
            def function(x, y):
                value = 1+x+2*y
                return value+1j*(.3+x-y) if kind=="complex" else value
            def measure(x, y):
                calls.append((x,y))
                return function(x,y)
            report = scan.run_configured(scan_mode=0, option=13, value_type=kind, shape=(161,241),
                   x_range=(-1,2), y_range=(2,4), functions={13:{"measure":measure,"truth":function}},
                   regression_model=model, joint_stopping="adaptive", adaptive_tolerance=.003,
                   scan_order=1, compare_refit=False, verbose=False)
            results = [r[-1] for r in scan.iter_scans(report["experiments"])]
            blind, = [x for x in results if not x['has_ground_truth']]
            known, = [x for x in results if x['has_ground_truth']]
            self.assertNotIn("ground_truth", blind)
            self.assertEqual(len(set(calls)), len(calls))
            self.assertEqual(len(calls), blind['n_measured'])
            self.assertEqual(blind["joint_stopping"], "adaptive")
            self.assertGreater(blind["calibration_n"], 0)
            self.assertTrue(blind["history"][-1]["validation_pass"])
            self.assertEqual(blind["validation_n"], 168)
            self.assertEqual(blind["stop_reason"],"stable")
            np.testing.assert_array_equal(known['coords'], blind['coords'])
            np.testing.assert_array_equal(known['accelerated_final'], blind['accelerated_final'])
            self.assertEqual(blind["n_measured"], sum(h["new_measured"] for h in blind["history"]))
            self.assertAlmostEqual(blind["prediction_tolerance"],.003)
            self.assertEqual(report['stage_log'][-1]['validation_n'], 168)
            self.assertTrue(report['comparison'][-1]['joint_stopping']=='adaptive')

    def test_independent_failure_blocks_exit(self):
        grid = scan.ScanGrid((161, 161), (0, 1), (0, 1))
        surprise = set()
        select = scan._independent_probes
        def remember(*args):
            q = select(*args)
            surprise.update(map(tuple, q))
            return q
        def measure(stage, q):
            a = 1.+grid.xy(q).sum(axis=1)
            return a+np.array([float(tuple(pt) in surprise) for pt in q])
        with patch.object(scan, "_independent_probes", side_effect=remember):
            run=scan._joint_sample(grid, "real", measure, 1, 4, scan.RBF_MEMBERS, .99,
                                   0, "all", None, None, 2048, joint_stopping="adaptive")
        self.assertTrue(surprise)
        self.assertFalse(run["history"][1]["validation_pass"])
        self.assertNotIn(run["stop_reason"], ["confirmed", "stable", "noise confirmed"])
        self.assertGreater(len(run['history']),2)
        self.assertEqual(len(surprise), run["validation_n"])
        self.assertEqual(run["n_measured"], run["mask"].sum())

    def test_adaptive_stopping_without_count_cap(self):
        grid=scan.ScanGrid((161, 241), (-5., 7.), (8., 16.))
        def measure(stage, rc):
            y, x = grid.unit_rc(rc).T
            return 1 + .2*x + .4*y + 1j*(.5*y-.1*x)
        for order in (1,2,3):
            result=scan._joint_sample(grid, "complex", measure, 2, 4, scan.RBF_MEMBERS, .99,
                                      order, "all", None, None, 2048, joint_stopping="adaptive",
                                      budget_control=False, detail_analysis=True)
            self.assertIsNone(result['budget'])
            self.assertTrue(result['history'][-1]['validation_pass'])
            self.assertEqual(result['validation_n'],168)
            self.assertEqual(result['n_measured'],result['mask'].sum())
            self.assertIn('delta_s_pct',result['history'][-1])
            if order==1:
                mask=result['mask']
            else:
                np.testing.assert_array_equal(result['mask'],mask)

    def test_noise_cap_and_smoothing(self):
        grid=scan.ScanGrid((563,563),(0,1),(0,1))
        y,x=np.meshgrid(grid.y,grid.x,indexing="ij")
        signal=(1+.1*np.cos(2*np.pi*(2*x+y)))*np.exp(1j*(2*x-.3*y))
        rng=np.random.default_rng(1923)
        noise=(rng.normal(size=grid.shape)+1j*rng.normal(size=grid.shape))/np.sqrt(2)
        for amplitude in (.01,.04):
            observed=signal+amplitude*noise
            def measure(stage,rc):
                return observed[tuple(rc.T)]
            result=scan._joint_sample(grid,"complex",measure,1,4,scan.RBF_MEMBERS,.99,
                                      1,"all",None,None,2048,joint_stopping="adaptive")
            level=result["estimated_noise_ratio"]
            self.assertAlmostEqual(level,amplitude,delta=.3*amplitude)
            self.assertAlmostEqual(result["prediction_tolerance"],min(.01,np.hypot(.003,level)))
            if amplitude==.04:
                self.assertEqual(result["prediction_tolerance"],.01)
            else:
                self.assertEqual(result["smoothing"],"qr")
            if result["stop_reason"] in ("stable","confirmed","noise confirmed"):
                self.assertTrue(result["history"][-1]["validation_pass"])

    def test_limits_and_invalid_arguments(self):
        grid = scan.ScanGrid((90, 90), (0,1), (0,1))
        def measure(stage, rc):
            return 1 + grid.xy(rc).sum(axis=1)
        for args in (("missing",.003), ("adaptive",0.), ("adaptive",.011), ("adaptive",np.nan), ("adaptive",True)):
            with self.assertRaises(ValueError):
                scan._stopping_settings(*args)
        run = scan._joint_sample(grid, "real", measure, 1, 4, scan.RBF_MEMBERS,.99,
                                 0,"all",None,None,48,joint_stopping="adaptive")
        self.assertNotIn(run["stop_reason"], ["stable", "confirmed", "noise confirmed"])
        self.assertEqual(run["validation_n"], 0)
        for policy, expected in [("baseline",.003), ("strict",.001)]:
            run=scan._joint_sample(grid,"real",measure,1,4,scan.RBF_MEMBERS,.99,
                                   0,"all",None,None,2048,joint_stopping=policy)
            self.assertEqual(run['prediction_tolerance'],expected)
            self.assertEqual(run['validation_n']+run['calibration_n'],0)
            self.assertEqual(scan.NRMSE_TARGET,.01)


if __name__ == "__main__":
    unittest.main()
