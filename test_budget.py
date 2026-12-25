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

    def test_k20_per_function_and_model(self):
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
        rows,trace = scan.joint_benchmark_pair(7,"real")
        report = scan.run_configured(option=7, value_type="real", scan_mode=1,
            regression_model=0, compare_refit=True,verbose=False)
        for _,_,_,m,_,item in scan.iter_scans(report["experiments"]):
            expected = rows[m-1]
            self.assertEqual(expected["measured"],item["n_measured"])
            self.assertEqual(expected["f_max"],item["f_max"])
            self.assertEqual(expected["nrmse_final"],item["audit"]["nrmse_final"])
            self.assertEqual(expected["nrmse_k10"],item["audit"]["nrmse_k10"])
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
