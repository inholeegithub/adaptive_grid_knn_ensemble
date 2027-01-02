"""Run with python -m unittest results_continuous_noise.test_continuous_noise."""
import ast
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scan_7stage_retrain as app


class NoiseTests(unittest.TestCase):
    def test_weights_and_limits(self):
        levels = np.array([0., .003, .005, .01, .02, .03, 1.])
        w = app._noise_weight(levels)
        self.assertTrue((np.diff(w) > 0).all())
        self.assertAlmostEqual(w[3], .5)
        tolerances = [app._noise_limit((.003, .01), a) for a in w]
        self.assertTrue((np.diff(tolerances) > 0).all())
        self.assertLessEqual(max(tolerances), .01)
        self.assertAlmostEqual(app._noise_limit((.007, .004), w[1]), .004)
        for t in (.005, .02):
            self.assertAlmostEqual(app._noise_weight(t-1e-10), app._noise_weight(t+1e-10))

    def test_full_asymmetric_field_preserved_at_zero_noise(self):
        rng = np.random.default_rng(7)
        for shape in [(17, 20), (20, 17)]:
            axes = tuple(np.linspace(0, 1, n) for n in shape)
            values = rng.normal(size=shape) + 1j*rng.normal(size=shape)
            np.testing.assert_allclose(app._noise_blend(values, 0., axes, (None, None), .93),
                                       values, atol=1e-12)

    def test_backends_and_scale(self):
        rng = np.random.default_rng(4)
        axes = [np.linspace(0, 1, n) for n in (33, 41)]
        y, x = np.meshgrid(*axes, indexing="ij")
        values = np.exp(2j*np.pi*(3*x-y)) + .01*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
        for method in app.SMOOTHING_METHODS:
            info, scaled = {}, {}
            f, _ = app._smooth_surface(axes, values, smoothing=method, noise_info=info)
            g, _ = app._smooth_surface(axes, 8*values, smoothing=method, noise_info=scaled)
            self.assertAlmostEqual(info["smoothing_weight"], scaled["smoothing_weight"])
            np.testing.assert_allclose(8*f((21, 31)), g((21, 31)), rtol=1e-7, atol=1e-8)
            self.assertTrue(np.isfinite(f((21, 31))).all())

    def test_eligibility(self):
        grid = app.ScanGrid((200, 200))
        profiles = [np.ones(33, complex)]*2
        def check(a, b):
            return app._continuous_profile_test(grid, profiles, (a,b), 1., (33,33), .001)
        self.assertFalse(check(0., 0.))
        self.assertFalse(check(.002, .03))
        self.assertTrue(check(.003, .003))
        self.assertTrue(check(.03, .03))

    def test_no_leakage_and_one_confirmation(self):
        grid = app.input_grid(9, "complex")
        read, _ = app.make_reader(grid, 9, "complex", settings=app.antenna_settings())
        values = read(*np.meshgrid(grid.x, grid.y))
        rng = np.random.default_rng(2989)
        noise = rng.normal(size=grid.shape) + 1j*rng.normal(size=grid.shape)
        values += .01*np.sqrt(np.mean(abs(values)**2)/2)*noise
        def run(allowance):
            seen = []
            def take(stage, rc):
                seen.append(rc.copy())
                return values[tuple(rc.T)]
            with patch.object(app, "_borderline_noise_test", return_value=True):
                s = app._joint_sample(grid, "complex", take, 2, 4, app.RBF_MEMBERS,
                                      .99, 1, "all", None, None, allowance,
                                      joint_stopping="continuous_noise", adaptive_stage3_grid=True,
                                      signal_mode="legacy", smoothing="qr", detail_analysis=False)
            coords = np.vstack(seen)
            np.testing.assert_array_equal(coords, s['coords'])
            self.assertEqual(len(np.unique(coords, axis=0)), s["n_measured"])
            self.assertLessEqual(s["n_measured"], s["budget"])
            return s
        s, limited = run(2048), run(216)
        self.assertEqual(limited["stop_reason"], "probe limit")
        self.assertEqual(s["n_measured"], limited["n_measured"]+192)
        np.testing.assert_array_equal(s["coords"][:-192], limited["coords"])
        np.testing.assert_allclose(s["accelerated_final"], limited["accelerated_final"])
        h = s["history"]
        self.assertEqual([r["pooled_checks"] for r in h[2:]], [96, 192, 384])
        self.assertTrue(h[3]["confirmation_pending"])
        self.assertFalse(h[4]["confirmation_pending"])
        self.assertEqual(h[4]["new_measured"], 192)
        self.assertEqual(h[4]["smoothing_weight"], h[2]["smoothing_weight"])
        self.assertLessEqual(h[4]["prediction_tolerance"], .01)

    def test_paired_reference_counts(self):
        self.assertEqual(app.JOINT_STOPPING, "low_noise_only")
        for rule in ("stagewise", "continuous_noise"):
            row, = app.noise_benchmark(9, trials=1, snr_db=40, joint_stopping=rule, scan_order=1,
                                       adaptive_stage3_grid=True)
            self.assertEqual((row["M"],row["N5"],row["N10"]), (1370, 2704, 10609))
            self.assertFalse(row["joint5"])
            self.assertTrue(row["joint10"])
            self.assertAlmostEqual(row["A10"], row["A"])
            self.assertAlmostEqual(row["E10"], row["error"])
        for v in (None, np.inf, np.nan, "30", True):
            with self.assertRaises(ValueError):
                app.noise_benchmark(9, trials=1, snr_db=v)

    def test_notebook_parity(self):
        script = Path(app.__file__)
        nb = json.loads(script.with_suffix(".ipynb").read_text())
        def functions(src):
            return {n.name:ast.dump(n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
        code = functions(script.read_text())
        notebook = {}
        for c in nb['cells']:
            if c['cell_type']=='code':
                notebook.update(functions("".join(c['source'])))
        for name in ("_continuous_profile_test","_noise_limit","_noise_weight","_noise_blend","_even_basis",
                     "_borderline_noise_test","_smooth_surface","_stage_schedule","_joint_sample","noise_benchmark"):
            self.assertEqual(code[name],notebook[name])


if __name__ == "__main__":
    unittest.main()
