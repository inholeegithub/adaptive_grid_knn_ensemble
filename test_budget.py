"""Small regression tests using deterministic measurements only."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import scan_7stage_retrain as scan


class BudgetTests(unittest.TestCase):
    def run_scan(self, mode, **options):
        with contextlib.redirect_stdout(io.StringIO()):
            return scan.run_selected(mode, 13, "real", (33, 49), x_range=(0, 1), y_range=(0, 1),
                                     center_check=True, center_mode=2, fmax_mode=2,
                                     fmax_refit=1, var_threshold="auto", **options)[13]

    def test_cubic_grid_and_paired_queries(self):
        from scipy.interpolate import RectBivariateSpline
        y = np.array([0., .1, .3, .7, .8, 1.])
        x = np.linspace(0., 1., 9)
        q = np.array([[.8, .3], [.1, .2], [.8, .5], [0., 1.]])
        z = np.cos(2*y[:, None]-3*x)
        for values, power in [(z, False), (z**2, True), (z + 1j*z**2, False)]:
            baseline = scan._surface((y, x), values, 3, power)
            with patch("scipy.interpolate.RectBivariateSpline", wraps=RectBivariateSpline) as fit:
                rect = scan._surface((y, x), values, 3, power, cubic_backend="RectBivariateSpline")
                np.testing.assert_allclose(rect((17, 23)), baseline((17, 23)), atol=1e-12)
                np.testing.assert_allclose(rect(points=q), baseline(points=q), atol=1e-12)
                self.assertEqual(fit.call_count, 2 if np.iscomplexobj(values) else 1)
        for degree, size in [(3, 2), (5, len(y))]:
            args = ((y[:size], x), z[:size], degree)
            rect = scan._surface(*args, cubic_backend="RectBivariateSpline")
            np.testing.assert_array_equal(rect(points=q), scan._surface(*args)(points=q))

    @patch.object(scan, "JOINT_EARLY_LOCAL", False)
    @patch.object(scan, "JOINT_ADAPTIVE_ORDER", False)
    def test_joint_cubic_case5(self):
        grid = scan.ScanGrid(scan.k20_shape(5, "complex"), (0, 1), (0, 1))
        reader, _ = scan.make_reader(grid, 5, "complex", settings=scan.antenna_settings())

        def acquire(stage, rc):
            return reader(*grid.xy(rc).T)

        args = (grid, "complex", acquire, 2, 4, scan.RBF_MEMBERS, .99, 0, "all", None, None, 2048)
        baseline = scan._joint_sample(*args, cubic_backend="make_interp_spline")
        spec = baseline["grid_k10"]
        shape = spec["ny"], spec["nx"]
        expected = baseline["joint_surface"](shape)
        for backend in ("RectBivariateSpline", "hybrid"):
            with self.subTest(backend=backend), patch.object(scan, "JOINT_CUBIC", backend):
                fits = []

                def checkpoint(h):
                    fits.append([call.args[3] for call in build.call_args_list])
                    build.reset_mock()

                with patch.object(scan, "_tensor_spline", wraps=scan._tensor_spline) as build:
                    run = scan._joint_sample(*args, on_stage=checkpoint)
                early = "make_interp_spline" if backend == "hybrid" else "RectBivariateSpline"
                late = "RectBivariateSpline"
                self.assertEqual(fits, [[early], [], [early], [late, late], [late, late], [late]])
                self.assertEqual(run["cubic_backend"], backend)
                self.assertEqual(run["joint_method"], "local scattered cubic")
                np.testing.assert_array_equal(run["coords"], baseline["coords"])
                np.testing.assert_array_equal(run["stages"], baseline["stages"])
                for a, b in zip(run["history"], baseline["history"], strict=True):
                    np.testing.assert_allclose(a["mu_map"], b["mu_map"], atol=1e-12)
                    self.assertEqual(a["stage_fmax"], b["stage_fmax"])
                    if a["stage"] > 1:
                        self.assertAlmostEqual(a["check_nrmse"], b["check_nrmse"], places=12)
                np.testing.assert_allclose(run["joint_surface"](shape), expected, atol=1e-12)

    def test_joint_cubic_policy(self):
        first, second = "make_interp_spline", "RectBivariateSpline"
        self.assertEqual([scan._stage_cubic_backend("hybrid", s) for s in range(1, 8)],
                         [first, first, first, second, second, second, first])
        for policy in (first, second):
            self.assertTrue(all(scan._stage_cubic_backend(policy, s) == policy for s in range(1, 8)))
        with self.assertRaisesRegex(ValueError, "JOINT_CUBIC"):
            scan._stage_cubic_backend("invalid", 1)

    def test_hybrid_reuse_on_rectangular_grid(self):
        grid = scan.ScanGrid((89, 103), (0, 3), (-1, 1))

        def acquire(stage, rc):
            x, y = grid.xy(rc).T
            return x + 2*y

        args = (grid, "real", acquire, 1, 0, scan.RBF_MEMBERS, .99, 0, "all", None, None, 2048)
        make_surface = scan._surface
        calls = []

        def instrument(*args, **kwargs):
            fit = make_surface(*args, **kwargs)

            def evaluate(shape=None, points=None):
                if shape is not None:
                    calls.append(shape)
                return fit(shape, points)
            return evaluate

        for policy, enabled in [("hybrid", True), ("hybrid", False), ("make_interp_spline", True)]:
            calls.clear()
            with self.subTest(policy=policy, enabled=enabled), patch.object(scan, "JOINT_REUSE", enabled), \
                    patch.object(scan, "_radial_order", wraps=scan._radial_order) as sort, \
                    patch.object(np.fft, "fft2", wraps=np.fft.fft2) as fft, \
                    patch.object(scan, "_surface", side_effect=instrument):
                run = scan._joint_sample(*args, cubic_backend=policy)
                active = policy == "hybrid" and enabled
                self.assertEqual(run["joint_reuse"], active)
                self.assertEqual(len(run["history"]), 2)
                self.assertEqual(sort.call_count, 1 if active else 2)
                self.assertEqual(fft.call_count, 2)
                self.assertEqual(calls, [grid.shape] * (2 if active else 3))
                np.testing.assert_array_equal(run["accelerated_final"], run["joint_surface"](grid.shape))

    @patch.object(scan, "JOINT_EARLY_LOCAL", False)
    @patch.object(scan, "JOINT_ADAPTIVE_ORDER", False)
    def test_hybrid_preserves_probe_predictions(self):
        grid = scan.ScanGrid(scan.k20_shape(5, "complex"), (0, 1), (0, 1))
        reader, _ = scan.make_reader(grid, 5, "complex", settings=scan.antenna_settings())

        def acquire(stage, rc):
            return reader(*grid.xy(rc).T)

        args = (grid, "complex", acquire, 2, 4, scan.RBF_MEMBERS, .99, 0, "all", None, None, 2048)
        old = scan._joint_sample(*args, cubic_backend="hybrid", reuse=False)
        new = scan._joint_sample(*args, cubic_backend="hybrid", reuse=True)
        self.assertEqual(new["joint_method"], "local scattered cubic")
        for k in ("coords", "stages", "accelerated_final"):
            np.testing.assert_array_equal(old[k], new[k])
        for a, b in zip(old["history"], new["history"], strict=True):
            self.assertEqual(a["stage_fmax"], b["stage_fmax"])
            self.assertEqual(a["check_nrmse"], b["check_nrmse"])
            np.testing.assert_array_equal(a["mu_map"], b["mu_map"])
        last = new["history"][-1]
        self.assertEqual(last["validation_n"], 256)
        held_out = tuple(last["validation_coords"].T)
        idx = tuple(last["batches"][-2].T)
        predicted = new["accelerated_final"]
        np.testing.assert_array_equal(last["mu_map"][held_out], predicted[held_out])
        self.assertFalse(np.shares_memory(predicted, last["mu_map"]))
        np.testing.assert_array_equal(last["mu_map"][idx], new["measured"][idx])
        self.assertTrue(np.any(predicted[idx] != last["mu_map"][idx]))
        np.testing.assert_array_equal(predicted, new["joint_surface"](grid.shape))

    def local_case(self, number, mode, *, checks=2048, **policy):
        grid = scan.ScanGrid(scan.k20_shape(number, mode), (0, 1), (0, 1))
        reader, _ = scan.make_reader(grid, number, mode, settings=scan.antenna_settings())

        def acquire(stage, rc):
            return reader(*grid.xy(rc).T)

        return scan._joint_sample(grid, mode, acquire, 2, 4, scan.RBF_MEMBERS, .99,
                                  0, "all", None, None, checks, joint_stopping="baseline", **policy)

    def test_baseline_local_stop_keeps_prescribed_order(self):
        run = self.local_case(1, "real")
        self.assertTrue(run["early_local"])
        self.assertFalse(run["adaptive_order"])
        last = run["history"][-1]
        self.assertEqual((last["stage"], run["n_measured"]), (4, 3652))
        self.assertEqual((last["transfer_degree"], last["transfer_n"], last["checked"]), (5, 0, 32))
        self.assertEqual(last["transfer_nrmse"], {})
        idx = tuple(last["batches"][-1].T)
        self.assertAlmostEqual(scan._relative_error(run["accelerated_final"][idx], run["measured"][idx]),
                               last["check_nrmse"], places=12)

    def test_local_stop_does_not_reuse_selection_points(self):
        original = self.local_case(1, "real", early_local=False, adaptive_order=False)
        revised = self.local_case(1, "real", adaptive_order=True)
        self.assertEqual((len(original["history"]), original["n_measured"]), (5, 4264))
        self.assertEqual((len(revised["history"]), revised["n_measured"]), (4, 3652))
        self.assertEqual(revised["stop_reason"], "stable")
        np.testing.assert_array_equal(revised["coords"], original["coords"][:3652])
        last = revised["history"][-1]
        self.assertEqual((last["transfer_n"], last["checked"]), (16, 16))
        self.assertEqual(last["transfer_degree"], 3)
        self.assertLess(last["transfer_nrmse"][3], last["transfer_nrmse"][5])
        q = last["batches"][-1]
        predicted = revised["accelerated_final"]
        np.testing.assert_array_equal(predicted, revised["joint_surface"](predicted.shape))
        for points, expected in ((q[::2], last["transfer_nrmse"][3]), (q[1::2], last["check_nrmse"])):
            idx = tuple(points.T)
            self.assertAlmostEqual(scan._relative_error(predicted[idx], revised["measured"][idx]),
                                   expected, places=12)
        control = last["mu_map"]
        np.testing.assert_array_equal(control[tuple(q[::2].T)], predicted[tuple(q[::2].T)])
        np.testing.assert_array_equal(control[tuple(q[1::2].T)], revised["measured"][tuple(q[1::2].T)])

    def test_local_order_and_frequency_guard(self):
        run = self.local_case(1, "complex", adaptive_order=True)
        self.assertEqual([h["transfer_degree"] for h in run["history"][3:]], [5, 3])
        self.assertGreater(run["history"][3]["frequency_change"], scan.FMAX_REL_TOL)
        for h in run["history"][3:]:
            scores = h["transfer_nrmse"]
            self.assertEqual(h["transfer_degree"], min(scores, key=scores.get))
        self.assertEqual(run["stop_reason"], "stable")
        run = self.local_case(5, "real", adaptive_order=True)
        self.assertGreater(run["history"][4]["frequency_change"], scan.FMAX_REL_TOL)
        self.assertEqual(run["history"][5]["method"], "local scattered cubic")
        self.assertEqual(run["history"][5]["transfer_n"], 0)

    def test_local_early_stop_without_extra_measurements(self):
        old = self.local_case(5, "complex", early_local=False, adaptive_order=False)
        new = self.local_case(5, "complex")
        self.assertEqual((len(old["history"]), len(new["history"])), (6, 5))
        last = new["history"][-1]
        self.assertEqual((last["transfer_degree"], last["transfer_n"], last["checked"]), (3, 0, 32))
        np.testing.assert_array_equal(new["coords"], old["coords"][:new["n_measured"]])
        self.assertEqual(new["stop_reason"], "stable")
        self.assertEqual(new["n_measured"], np.unique(new["coords"], axis=0).shape[0])
        self.assertEqual(new["n_measured"], old["history"][4]["cum_measured"])
        self.assertLessEqual(new["history"][-1]["check_nrmse"], scan.JOINT_ERROR)
        self.assertLessEqual(new["history"][-1]["frequency_change"], scan.FMAX_REL_TOL)
        other = self.local_case(5, "complex", reuse=False)
        np.testing.assert_array_equal(other["coords"], new["coords"])
        np.testing.assert_array_equal(other["accelerated_final"], new["accelerated_final"])

    def test_short_probe_budget_preserves_fixed_order(self):
        # After 24 pilot checks and 32 stage-3 checks only eight probes remain.
        run = self.local_case(1, "real", checks=64, adaptive_order=True)
        last = run["history"][-1]
        self.assertEqual((last["stage"], last["transfer_n"], last["checked"]), (4, 0, 8))
        self.assertEqual(last["transfer_degree"], 5)
        self.assertEqual(run["stop_reason"], "budget")

    def test_two_band_decision(self):
        # The same band must have support on both axes.
        wide = (14, 2., 5.e-6, 3.e-5)
        narrow = (14, 2., 2.e-5, 0.)
        self.assertEqual(scan._profile_policy([wide,wide]), (True,.5))
        self.assertEqual(scan._profile_policy([narrow,narrow]), (True,1.))
        self.assertFalse(scan._profile_policy([wide,narrow])[0])
        self.assertFalse(scan._profile_policy([(10,2.,2.e-5,2.e-5)]*2)[0])
        self.assertFalse(scan._profile_policy([(14,4.,2.e-5,2.e-5)]*2)[0])

    def test_band_uses_only_excess_frequencies(self):
        for n in (33,65,97,129):
            x = np.arange(n)
            for signal in (np.zeros(n), np.exp(2j*np.pi*(n//3)*x/n)):
                bw,crest,tail,wide = scan._line_features(signal)
                self.assertEqual(wide,0.)
                self.assertTrue(np.isfinite([bw,crest,tail,wide]).all())

    def test_same_scan_with_or_without_truth(self):
        def plane(x, y):
            return x + 2*y

        visits = []
        def instrument(x, y):
            visits.append((x, y))
            return plane(x, y)

        measured = self.run_scan(2, custom_function=instrument)
        validated = self.run_scan(1, custom_function=plane)
        self.assertEqual(len(visits), measured["n_measured"])
        self.assertEqual(len(set(visits)), len(visits))
        self.assertIsNone(measured["audit"]["strict_pass"])
        np.testing.assert_array_equal(measured["coords"], validated["coords"])
        np.testing.assert_allclose(measured["accelerated_k10"], validated["accelerated_k10"])
        self.assertTrue(validated["audit"]["avoidance_pass"])
        for h in measured["history"]:
            self.assertLessEqual(len(h["fit_coords"]), h["available"])
        self.assertLessEqual(measured["n_fmax_extra"], max(0,measured["budget"]-measured["n_fit"]))

    def test_unknown_frequency_cannot_pass(self):
        r = self.run_scan(1, custom_function=lambda x,y: 1.)
        self.assertIsNone(r["audit"]["truth_avoidance_pct"])
        self.assertFalse(r["audit"]["strict_pass"])

    def test_initial_limit_checked_before_read(self):
        with patch.object(scan, "INITIAL_LIMIT", 25):
            with self.assertRaisesRegex(ValueError, "INITIAL_LIMIT"):
                self.run_scan(2, base_stride=1, custom_function=lambda x,y: self.fail("unexpected read"))

    def test_legacy_and_disabled_grid(self):
        r = self.run_scan(1, custom_function=lambda x,y: x+y, budget_control=False, compute_k10=False)
        self.assertEqual(len(r["history"]),7)
        self.assertIsNone(r["accelerated_k10"])
        self.assertFalse(r["audit"]["strict_pass"])
        np.testing.assert_array_equal(r["prediction"], r["accelerated_final"])

    def test_negative_rate_is_visible(self):
        self.assertLess(scan.measurement_stats(500,1,1,1)["avoidance_ratio"],0)

    def fixed_dipole(self):
        """Replay the same real Case 7 readings so separate scans receive identical inputs."""
        read, info = scan.make_antenna(7, "real", scan.antenna_settings())
        fixed = np.vectorize(scan._cached_measure(read), otypes=[float])
        return patch.object(scan, "make_antenna", return_value=(fixed, info))

    def test_k20_per_function_and_model(self):
        with self.fixed_dipole():
            report = scan.run_configured(option=[7,13], value_type="real", scan_mode=0,
                regression_model=0, compare_refit=False, verbose=False, scan_order=1)
        self.assertEqual(len(report["mode_checks"]),4)
        for record in report["mode_checks"]:
            self.assertTrue(record["same_coordinates"] and record["same_prediction"])
        for _,_,_,_,number,item in scan.iter_scans(report["experiments"]):
            self.assertEqual(item["shape"],scan.k20_shape(number,"real"))
            self.assertEqual(item["n_measured"],len(np.unique(item["coords"],axis=0)))
            self.assertEqual(item["n_measured"],item["n_fit"]+item["n_fmax_extra"])
            self.assertTrue(item["controlled"])
            self.assertIn("progress",item)
            if item["has_ground_truth"]:
                self.assertTrue(item["audit"]["strict_pass"])

    def test_k20_mixed_shapes_and_override(self):
        self.assertEqual(scan.k20_shape(2,"real"),(1700,1700))
        self.assertEqual(scan.k20_shape(2,"complex"),(1359,1359))
        result = scan.run_configured(option=[7,13],value_type="complex",scan_mode=2,
            regression_model=2,compare_refit=False,verbose=False)
        self.assertEqual({r["final_nx"] for r in result["comparison"]},{90,233})
        manual = scan.run_configured(option=13,shape=(33,49),scan_mode=1,
            regression_model=1,compare_refit=False,verbose=False)
        item = next(scan.iter_scans(manual["experiments"]))[-1]
        self.assertNotIn("compact_surface",item)
        self.assertEqual(item["shape"],(33,49))

    def test_custom_source_not_profiled(self):
        result = scan.run_configured(option=13,value_type="real",scan_mode=2,
            regression_model=1,custom_function=lambda x,y:x*y,compare_refit=False,verbose=False)
        item = next(scan.iter_scans(result["experiments"]))[-1]
        self.assertNotIn("compact_surface",item)

    def test_official_scope(self):
        self.assertEqual(scan.BENCHMARK_IDS, tuple(range(1,13)))
        with patch.object(scan, "make_reader", side_effect=AssertionError("unexpected read")):
            with self.assertRaises(ValueError):
                scan.joint_benchmark_pair(13,"real")
            with self.assertRaises(ValueError):
                scan.benchmark_case(13,1,"real")
            with self.assertRaises(ValueError):
                scan.benchmark_all(numbers=[1,13],path=None)
        rows = [dict(option=n,model=scan.MODEL_NAMES[m],value_type=v)
                for n in range(1,13) for m in (1,2) for v in ("real","complex")]
        scan.check_benchmark_coverage(rows)
        for bad in (rows[:-1],rows+[rows[0]],rows[:-1]+[dict(rows[-1],option=13)]):
            with self.assertRaises(ValueError):
                scan.check_benchmark_coverage(bad)

    def test_same_signal_under_every_id(self):
        def surface(x,y):
            return np.cos(11*x)+np.sin(4*y)
        numbers = tuple(range(1,14))
        self.assertEqual(scan.selected_options(0), numbers[:5])
        self.assertEqual(scan.selected_options("all"), numbers)
        report = scan.run_configured(option="all",shape=(97,97),scan_mode=2,
            functions={n:surface for n in numbers}, value_type="real",compute_k10=False,
            regression_model=1,compare_refit=False, verbose=False)
        results = [r[-1] for r in scan.iter_scans(report["experiments"])]
        self.assertEqual(len(results),13)
        for item in results:
            self.assertIn("joint_surface",item)
            np.testing.assert_array_equal(item["coords"],results[0]["coords"])
            np.testing.assert_array_equal(item["accelerated_final"],results[0]["accelerated_final"])
            self.assertEqual(item["progress"],results[0]["progress"])

    def test_joint_device_and_separate_reference(self):
        visits = []
        def read(x,y):
            visits.append((x,y))
            return x+2*y
        def reference(x,y):
            self.assertGreater(len(visits),81)
            return x+2*y
        report = scan.run_configured(option=13, value_type="real", scan_mode=0,
            regression_model=1, functions={13:{"measure":read,"truth":reference}},
            compare_refit=False,verbose=False)
        self.assertEqual(len(visits),len(set(visits)))
        measured,valid = [r[-1] for r in scan.iter_scans(report["experiments"])]
        self.assertEqual(measured["n_measured"],len(visits))
        self.assertEqual(valid["stop_reason"],"stable")
        self.assertLessEqual(valid["history"][-1]["frequency_change"],scan.FMAX_REL_TOL)
        self.assertLessEqual(valid["history"][-1]["check_nrmse"],scan.JOINT_ERROR)
        self.assertNotIn("ground_truth",measured)
        np.testing.assert_array_equal(measured["coords"],valid["coords"])

    def test_joint_full_run_matches_audit(self):
        with self.fixed_dipole():
            rows,trace = scan.joint_benchmark_pair(7,"real")
            report = scan.run_configured(option=7, value_type="real", scan_mode=1,
                regression_model=0, compare_refit=True,verbose=False)
        for _,_,_,m,_,item in scan.iter_scans(report["experiments"]):
            expected = rows[m-1]
            self.assertEqual(expected["measured"],item["n_measured"])
            self.assertEqual(expected["f_max"],item["f_max"])
            self.assertEqual(expected["nrmse_final"],item["audit"]["nrmse_final"])
            self.assertEqual(expected["nrmse_k10"],item["audit"]["nrmse_k10"])
            for key in ("accelerated_final", "accelerated_k10"):
                np.testing.assert_array_equal(item[key], item["joint_surface"](item[key].shape))
            self.assertEqual(len(item["history"]),sum(h["model"]==expected["model"] for h in trace))

    def test_joint_undefined_frequency(self):
        report = scan.run_configured(option=13, value_type="real", scan_mode=1,
            custom_function=lambda x,y:1.,regression_model=1,compare_refit=False,verbose=False)
        item = next(scan.iter_scans(report["experiments"]))[-1]
        self.assertEqual(item["stop_reason"],"no spectrum")
        self.assertFalse(item["audit"]["strict_pass"])
        self.assertIsNone(item["f_max"])

    def test_progress_before_and_after_probes(self):
        for mode in (1,2):
            item = self.run_scan(mode,custom_function=lambda x,y:np.cos(8*x+y))
            rows = item["progress"]
            self.assertEqual(len(rows),len(item["history"])+1)
            self.assertEqual(rows[-2]["measured"],item["n_fit"])
            self.assertEqual(rows[-1]["measured"],item["n_measured"])
            self.assertEqual(rows[-1]["f_max"],item["f_max"])
            for row,h in zip(rows,item["history"]):
                self.assertEqual(row["f_max"],h["cubic_fmax"])
            if mode==1:
                self.assertEqual(rows[-1]["nrmse"],item["audit"]["nrmse_final"])
                self.assertEqual(rows[0]["nrmse"],scan._relative_error(
                    item["history"][0]["mu_map"],item["ground_truth"]))
            else:
                self.assertTrue(all("nrmse" not in r for r in rows))
            fig = scan.plot_stage_metrics(item)
            self.assertEqual(len(fig.axes), 2 if mode==1 else 1)
            scan.plt.close(fig)


if __name__ == "__main__":
    unittest.main()
