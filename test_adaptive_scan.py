"""정답 유무와 k=10 측정 회피율 검증. python -m unittest test_adaptive_scan"""

import io
import math
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import adaptive_scan as scan
from adaptive_core import FastKNNEnsemble, format_measurement_stats, measurement_stats, resolve_grid_shape
from measurement_driver import run_live_scan


class ScanModesTest(unittest.TestCase):
    def test_knn_distance_and_weights_use_physical_spacing(self):
        # 첫 점은 오른쪽으로 한 칸, 둘째 점은 아래로 두 칸 떨어져 있습니다.
        points = np.array([[3, 5], [5, 4]])
        query = np.array([[3, 4], [3, 5]])
        for dx, dy in [(1., 1.), (4., 1.), (4e-9, 1e-9)]:
            with self.subTest(dx=dx, dy=dy):
                model = FastKNNEnsemble(spacing=(dx, dy))
                model.fit(points, np.array([1., 0.]))
                mu, _, distance = model.predict_points(query)
                self.assertTrue(math.isclose(distance[0], min(dx, 2 * dy), rel_tol=1e-12))
                expected = np.mean([1 / (1 + (dx / (2 * dy)) ** cfg["power"]) for cfg in model.configs])
                self.assertAlmostEqual(mu[0], expected)
                self.assertEqual(distance[1], 0.)
                self.assertEqual(mu[1], 1.)

    def test_physical_domain_and_both_avoidance_rates_in_both_modes(self):
        shape = (33, 65)
        bounds = dict(x_range=(-2., 6.), y_range=(10., 12.))
        dx, dy = 8 / 64, 2 / 32
        for dtype in ("real", "complex"):
            with self.subTest(dtype=dtype), redirect_stdout(io.StringIO()):
                known = scan.run_scan(True, dtype, shape, **bounds)
                self.assertEqual(known["ground_truth"].shape, shape)
                calls = []

                def read_one(x, y):
                    calls.append((x, y))
                    return known["ground_truth"][round((y - 10) / dy), round((x + 2) / dx)]

                measured = scan.run_scan(False, dtype, shape, read_one=read_one, **bounds)
                expected = [(-2 + c * dx, 10 + r * dy) for r, c in known["coords"]]
                self.assertEqual(calls, expected)
                self.assertIn((-2., 10.), calls)
                self.assertIn((6., 12.), calls)
                np.testing.assert_array_equal(known["prediction"], measured["prediction"])
                for result in (known, measured):
                    np.testing.assert_array_equal(result["coords_xy"], expected)
                    summary = scan.scan_summary(result)
                    self.assertEqual(summary["spacing"], (dx, dy))
                    self.assertEqual(summary["lengths"], (8., 2.))
                    self.assertEqual(summary["x_range"], bounds["x_range"])
                    self.assertEqual(summary["y_range"], bounds["y_range"])
                    self.assertEqual(result["prediction"].shape, shape)
                    n = int(result["mask"].sum())
                    final = summary["final_grid"]
                    self.assertEqual((final["ny"], final["nx"]), shape)
                    self.assertAlmostEqual(final["kx"], 1 / (2 * dx * summary["f_max"]))
                    self.assertAlmostEqual(final["ky"], 1 / (2 * dy * summary["f_max"]))
                    self.assertEqual(final["k"], min(final["kx"], final["ky"]))
                    self.assertAlmostEqual(final["measurement_ratio"], n / math.prod(shape))
                    self.assertAlmostEqual(final["avoidance_ratio"], 1 - n / math.prod(shape))
                    mx, my = [math.ceil(20 * L * summary["f_max"]) + 1 for L in (8, 2)]
                    self.assertEqual((summary["grid_k10"]["nx"], summary["grid_k10"]["ny"]), (mx, my))
                    self.assertEqual(summary["grid_k10"]["k"], 10)
                    self.assertAlmostEqual(summary["grid_k10"]["measurement_ratio"], n / (mx * my))
                    self.assertAlmostEqual(summary["avoidance_ratio"], 1 - n / (mx * my))
                    report = format_measurement_stats(summary)
                    self.assertIn(f"공통 k={final['k']:.4f}", report)
                    for grid in (final, summary["grid_k10"]):
                        self.assertAlmostEqual(grid["measurement_ratio"] + grid["avoidance_ratio"], 1)
                        self.assertIn(f"실제 측정비율 {grid['measurement_ratio']:.4%}", report)
                        self.assertIn(f"회피율 {grid['avoidance_ratio']:.4%}", report)

    def test_invalid_ranges_stop_before_reading(self):
        for bad in [(1, 1), (5, -1), (np.nan, 4), (0, np.inf), (0,), (0, 1, 2), "12"]:
            for name in ("x_range", "y_range"):
                with self.subTest(axis=name, limits=bad), self.assertRaises(ValueError):
                    scan.run_scan(False, "real", (9, 13), read_one=lambda x, y: self.fail("장비 호출"),
                                  **{name: bad})

    def test_unit_change_preserves_neighbors_and_scales_frequency(self):
        with redirect_stdout(io.StringIO()):
            base = scan.run_scan(True, "real", (65, 129), x_range=(0., 3.), y_range=(0., 1.))
            small = scan.run_scan(True, "real", (65, 129), x_range=(0., 3e-9), y_range=(0., 1e-9))
        np.testing.assert_array_equal(base["coords"], small["coords"])
        np.testing.assert_allclose(base["prediction"], small["prediction"])
        self.assertAlmostEqual(base["f_max"], small["f_max"] * 1e-9)
        self.assertEqual(base["final_grid"].keys(), small["final_grid"].keys())
        for key, value in base["final_grid"].items():
            if key in ("kx", "ky", "k"):
                self.assertAlmostEqual(value, small["final_grid"][key], places=12)
            else:
                self.assertEqual(value, small["final_grid"][key])
        self.assertEqual(base["avoidance_ratio"], small["avoidance_ratio"])

    def test_csv_and_session_respect_nonzero_origin(self):
        shape = (17, 33)
        bounds = dict(x_range=(-3., 5.), y_range=(10., 12.))
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            measured = run_live_scan(shape, source="device", measure_point=lambda x, y: x + y,
                                     session=folder, **bounds)
            csv = Path(folder) / "measurements.csv"
            loaded = scan.load_measured_csv(csv, shape, **bounds)
            replay = run_live_scan(shape, source="replay", replay_csv=csv, **bounds)
            for result in (loaded, replay):
                np.testing.assert_array_equal(result["coords_xy"], measured["coords_xy"])
                self.assertEqual(result["grid_k10"], measured["grid_k10"])
                self.assertEqual(result["final_grid"], measured["final_grid"])
            with self.assertRaises(ValueError):
                scan.load_measured_csv(csv, shape, x_range=(0, 8), y_range=(10, 12))
            with self.assertRaises(ValueError):
                run_live_scan(shape, source="device", measure_point=lambda x, y: self.fail("재측정"),
                              session=folder, x_range=(0, 8), y_range=(10, 12))

    def test_rectangular_grid_in_both_notebook_modes(self):
        shape = (17, 33)
        calls = []

        def read_one(x, y):
            calls.append((x, y))
            return x + y

        with redirect_stdout(io.StringIO()):
            known = scan.run_scan(True, "real", shape=shape)
            with patch("builtins.input", return_value="17, 33") as prompt:
                measured = scan.run_scan(False, "real", shape=None, read_one=read_one)

        prompt.assert_called_once()
        self.assertEqual(known["ground_truth"].shape, shape)
        for result in (known, measured):
            summary = scan.scan_summary(result)
            self.assertEqual(summary["shape"], shape)
            final = summary["final_grid"]
            self.assertEqual((final["nx"], final["ny"]), (33, 17))
            self.assertEqual(final["total"], math.prod(shape))
            self.assertEqual(final["n_avoided"], np.count_nonzero(~result["mask"]))
            self.assertAlmostEqual(final["avoidance_ratio"], 1 - result["n_measured"] / math.prod(shape))
            self.assertIn("nx=33, ny=17", format_measurement_stats(summary))
            self.assertEqual(result["prediction"].shape, shape)
            self.assertEqual(result["mask"].shape, shape)
            self.assertEqual(len(result["history"]), 7)
        self.assertEqual(calls, [(col / 32, row / 16) for row, col in measured["coords"]])

    def test_grid_input(self):
        for text in ("257, 257", ""):
            with patch("builtins.input", return_value=text):
                self.assertEqual(resolve_grid_shape(None), (257, 257))
        for invalid in ((2, 33), (33, 0), (4.5, 20), "10, 20, 30", "a, b"):
            with self.subTest(shape=invalid), self.assertRaises(ValueError):
                scan.run_scan(False, "real", shape=invalid, read_one=lambda x, y: self.fail("잘못된 격자"))

    def test_notebook_modes_use_the_same_scan_but_only_evaluate_known_truth(self):
        with redirect_stdout(io.StringIO()):
            known = scan.run_scan(True, "complex", read_one=lambda x, y: self.fail("정답 모드의 장비 호출"))
            # 테스트 장비는 선택된 위치의 값만 돌려줍니다.
            calls = []

            def read_one(x, y):
                row, col = round(256 * y), round(256 * x)
                calls.append((row, col))
                return known["ground_truth"][row, col]

            with (patch.object(scan, "generate_synthetic_target", side_effect=AssertionError),
                  patch.object(scan, "component_rmse", side_effect=AssertionError),
                  patch.object(scan, "load_measured_csv", side_effect=AssertionError)):
                measured = scan.run_scan(False, "complex", read_one=read_one)

        np.testing.assert_array_equal(calls, known["coords"])
        np.testing.assert_allclose(measured["prediction"], known["prediction"])
        self.assertEqual(len(measured["history"]), 7)
        self.assertEqual(measured["oversampling_factor"], 10)
        self.assertEqual(measured["avoidance_ratio"], known["avoidance_ratio"])
        self.assertIn("ensemble_rmse", scan.scan_summary(known))
        self.assertNotIn("ensemble_rmse", scan.scan_summary(measured))
        self.assertNotIn("ground_truth", measured)
        self.assertTrue(all("rmse" not in h for h in measured["history"]))

    def test_notebook_rejects_missing_reader_or_invalid_settings(self):
        with patch.object(scan, "generate_synthetic_target", side_effect=AssertionError):
            for flag, dtype, message in [(False, "real", "read_one"),
                                         ("False", "complex", "HAS_GROUND_TRUTH"),
                                         (True, "other", "VALUE_TYPE")]:
                with self.subTest(flag=flag, dtype=dtype), self.assertRaisesRegex(ValueError, message):
                    scan.run_scan(flag, dtype)

    def test_direct_function_measures_each_requested_point_once(self):
        shape = (17, 25)
        for mode in ("real", "complex"):
            calls = []

            def read_one(x, y):
                calls.append((x, y))
                value = x + np.cos(y)
                return value if mode == "real" else complex(value, x * y)

            with (self.subTest(mode=mode), redirect_stdout(io.StringIO()),
                  patch.object(scan, "generate_synthetic_target", side_effect=AssertionError),
                  patch("measurement_driver._session", side_effect=AssertionError),
                  patch("measurement_driver._publish_request", side_effect=AssertionError)):
                result = run_live_scan(shape, source="device", mode=mode, measure_point=read_one,
                                       lengths=(3., 2.), base_stride=8)
                self.assertEqual(len(result["history"]), 7)
                self.assertFalse(result["has_ground_truth"])
                self.assertEqual(len(calls), result["n_measured"])
                self.assertEqual(len(set(calls)), result["n_acquired"])
                self.assertEqual(calls, [(c * 3 / 24, r * 2 / 16) for r, c in result["coords"]])
                self.assertIsNone(result["session"])
                self.assertEqual(result["oversampling_factor"], 10)
                self.assertAlmostEqual(result["avoidance_ratio"], 1 - len(calls) / result["n_total"])

    def test_device_session_reuses_readings_without_csv_requests(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            options = dict(source="device", base_stride=8, session=folder)
            first = run_live_scan(17, measure_point=lambda x, y: x + y, **options)
            second = run_live_scan(17, measure_point=lambda x, y: self.fail("중복 측정"), **options)
            self.assertEqual(second["n_acquired"], 0)
            self.assertEqual(first["avoidance_ratio"], second["avoidance_ratio"])
            self.assertTrue((Path(folder) / "measurements.csv").is_file())
            self.assertFalse(list(Path(folder).glob("request_*.csv")))

    def test_same_readings_with_and_without_ground_truth(self):
        shape = (17, 25)
        lx, ly = 3.0, 2.0
        for dtype in ("real", "complex"):
            with self.subTest(dtype=dtype), TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
                known = scan.scan_with_ground_truth(shape, base_stride=8, mode=dtype, Lx=lx, Ly=ly)
                path = Path(folder) / "measured.csv"
                scan.export_measurements(path, known["history"])
                self.assertTrue(known["has_ground_truth"])
                self.assertIn("ensemble_rmse", scan.scan_summary(known))
                self.assertIn("RMSE", format_measurement_stats(known))

                with patch.object(scan, "generate_synthetic_target", side_effect=AssertionError), \
                     patch.object(scan, "component_rmse", side_effect=AssertionError):
                    csv = scan.load_measured_csv(path, shape, mode=dtype, Lx=lx, Ly=ly)
                    replay = run_live_scan(shape, source="replay", mode=dtype, replay_csv=path,
                                           lengths=(lx, ly), base_stride=8)
                for unknown in (csv, replay):
                    self.assertFalse(unknown["has_ground_truth"])
                    self.assertNotIn("ground_truth", unknown)
                    self.assertNotIn("ensemble_rmse", scan.scan_summary(unknown))
                    self.assertNotIn("RMSE", format_measurement_stats(unknown))
                    np.testing.assert_array_equal(known["mask"], unknown["mask"])
                    np.testing.assert_allclose(known["prediction"], unknown["prediction"])

                n = int(known["mask"].sum())
                frequency = known["f_max"]
                total = (math.ceil(20 * lx * frequency) + 1) * (math.ceil(20 * ly * frequency) + 1)
                self.assertNotEqual(total, math.prod(shape))
                for result in (known, csv, replay):
                    self.assertEqual(result["oversampling_factor"], 10)
                    self.assertEqual(result["n_measured"], n)
                    self.assertEqual(result["n_total"], total)
                    self.assertEqual(result["n_avoided"], total - n)
                    self.assertAlmostEqual(result["avoidance_ratio"], 1 - n / total)
                    self.assertIn(f"측정 회피율 {1 - n / total:.4%}", format_measurement_stats(result))

    def test_constant_readings_keep_the_final_grid_without_a_k10_estimate(self):
        with redirect_stdout(io.StringIO()):
            result = scan.run_scan(False, "real", shape=(65, 97), read_one=lambda x, y: 1.0)
        summary = scan.scan_summary(result)
        final = summary["final_grid"]
        self.assertEqual((final["nx"], final["ny"]), (97, 65))
        self.assertEqual(final["total"], 65 * 97)
        for key in ("kx", "ky", "k"):
            self.assertIsNone(final[key])
        self.assertAlmostEqual(final["measurement_ratio"], summary["n_measured"] / (65 * 97))
        self.assertAlmostEqual(final["avoidance_ratio"], 1 - summary["n_measured"] / (65 * 97))
        self.assertIsNone(summary["grid_k10"])
        self.assertIsNone(summary["avoidance_ratio"])
        report = format_measurement_stats(summary)
        self.assertIn(f"최종 격자 기준 회피율 {final['avoidance_ratio']:.4%}", report)
        self.assertIn("산출 불가", report)

    def test_unavailable_frequency_never_uses_input_size_for_k10(self):
        samples = np.array([(0, 0, 1.), (4, 4, 1.), (4, 0, 1.)],
                           dtype=[("row", int), ("col", int), ("value", float)])
        result = scan.predict_from_measurements(samples, (5, 5))
        self.assertIsNone(result["n_total"])
        self.assertIsNone(result["avoidance_ratio"])
        self.assertIn("산출 불가", format_measurement_stats(result))
        with self.assertRaisesRegex(ValueError, "중복"):
            scan.predict_from_measurements(samples[[0, 1, 2, 0]], (5, 5))

    def test_negative_avoidance_is_not_clipped(self):
        stats = measurement_stats(500, 1.0, 1.0, 1.0)
        self.assertEqual(stats["n_total"], 21 * 21)
        self.assertLess(stats["avoidance_ratio"], 0)
        self.assertIn("기준 초과", format_measurement_stats(stats))

    def test_pending_request_is_not_a_measurement(self):
        with TemporaryDirectory() as session, redirect_stdout(io.StringIO()):
            result = run_live_scan(17, source="csv", session=session, base_stride=8)
            self.assertEqual(result["status"], "waiting")
            self.assertEqual(result["n_measured"], 0)
            self.assertNotIn("avoidance_ratio", result)
            with self.assertRaises(ValueError):
                scan.scan_summary(result)
