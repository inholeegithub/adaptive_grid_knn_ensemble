"""Regression tests for physical coordinates, the fitted regressors and rectangular scans."""
import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

import scan_7stage_retrain as scan


class RangeTests(unittest.TestCase):
    def test_endpoint_counts_and_overrides(self):
        xr, yr = (-.5, 1.5), (10., 11.)
        self.assertEqual(scan.k20_shape(5, "complex", xr, yr), (563, 1125))
        self.assertEqual(scan.k20_shape(5, "complex", yr, xr), (1125, 563))
        self.assertEqual(scan.k20_shape(5, "complex", (0, .25), yr), (563, 142))
        with patch.multiple(scan, X_RANGE=xr, Y_RANGE=yr, F_PRIOR=2.5):
            self.assertEqual(scan.input_grid(101, "real").shape, (101, 201))
            self.assertEqual(scan.input_grid(101, "real", (71, 90)).shape, (71, 90))
            self.assertEqual(scan.k20_shape(5, "complex"), (101, 201))
        for prior in (0, -1, True, np.nan, np.inf):
            with self.assertRaises(ValueError):
                scan.input_grid(5, "real", f_prior=prior)
        for invalid in [(1, 1), (1, 0), (0, np.nan), (0, np.inf)]:
            with self.assertRaises(ValueError):
                scan.input_grid(5, "real", x_range=invalid)

    def test_coordinate_roundtrip(self):
        g = scan.ScanGrid((129, 257), (-2, 6), (10, 12))
        self.assertEqual((g.dx, g.dy), (.03125, .015625))
        rc = np.array([[0, 0], [93, 178], [128, 256]])
        x, y = g.xy(rc).T
        u, v = g.to_unit(x, y)
        np.testing.assert_allclose(g.unit_rc(rc), np.column_stack((v, u)))
        np.testing.assert_allclose(g.from_unit(u, v), (x, y))
        np.testing.assert_array_equal(np.column_stack(g.indices(x, y)), rc)
        self.assertEqual(g.stage_shape(21), (21, 81))
        self.assertLessEqual(np.prod(g.stage_shape(9, budget=100)), 100)
        np.testing.assert_allclose(g.unit_rc([[32.5, 121.25]]), [[32.5/128, 121.25/256]])

    def test_minmax_regression_metric_and_physical_distance(self):
        rng = np.random.default_rng(811)
        rc = rng.choice(33 * 33, 40, replace=False)
        rc = np.column_stack(np.unravel_index(rc, (33, 33)))
        query = rng.uniform(0, 32, (7, 2))
        info = dict(selected=0, parameters=[])
        for model in (1, 2):
            for z in (rng.normal(size=40), rng.normal(size=40)+1j*rng.normal(size=40)):
                means = []
                for factor, bounds in [(1, (0, 1)), (3, (-2, 6))]:
                    g = scan.ScanGrid((33, factor*32+1), bounds, (10, 12), regression_scaling="minmax")
                    points, queries = rc*[1, factor], query*[1, factor]
                    reg = scan._new_ensemble(g, info, model, 4, scan.RBF_MEMBERS)
                    reg.fit(points, z)
                    mu, var, dist, members = reg.predict_points(queries, return_members=True)
                    expected = cdist(g.offsets(queries), g.offsets(points)).min(axis=1)
                    np.testing.assert_allclose(dist, expected)
                    means.append((mu, var, members))
                for a, b in zip(*means):
                    np.testing.assert_allclose(a, b, rtol=2e-10, atol=1e-11)

    def test_complex_grid_and_fractional_queries(self):
        g = scan.ScanGrid((33, 65), (-5, 3), (2, 3))
        info = dict(selected=1, parameters=[1.2, -2.1])
        rc = scan._mesh(np.arange(0, 33, 4), np.arange(0, 65, 8))
        x, y = g.xy(rc).T
        values = np.exp(1j*(.5*x-y)) * (x + .7*y)
        for model in (1, 2):
            reg = scan._new_ensemble(g, info, model, 4, scan.RBF_MEMBERS)
            reg.fit(rc, values)
            spec = scan.uniform_grid_stats(.75, 0, *g.lengths, k=10)
            r = dict(grid=g, grid_k10=spec, model=reg, prediction=np.empty(g.shape, complex))
            out, field = scan.predict_k10(r)
            self.assertEqual(out.shape, (16, 121))
            self.assertEqual((out.x_range, out.y_range), (g.x_range, g.y_range))
            points = np.array([[0,0], [3,13], [6,17], [15,120]])
            query = out.unit_rc(points) * g.intervals
            np.testing.assert_allclose(field[tuple(points.T)], reg.predict_points(query)[0], atol=2e-9)

    def test_fft_and_fourth_derivatives(self):
        g = scan.ScanGrid((97,129), (-2,6), (10,12))
        x, y = np.meshgrid(g.x, g.y)
        field = np.exp(2j*np.pi*(1.5*x+3*y))
        radius, order = scan._radial_order(g.shape, *g.lengths)
        bins = radius[np.argsort(order)].reshape(g.shape)
        self.assertAlmostEqual(bins[6,12], np.hypot(12/(129*g.dx), 6/(97*g.dy)))
        f = scan.estimate_ground_truth_f_max(field, 8, 2)
        self.assertAlmostEqual(scan.estimate_ground_truth_f_max(field, 16, 4), f/2)
        self.assertAlmostEqual(scan.estimate_ground_truth_f_max(field.T, 2, 8), f)
        for fn in (scan.compute_4th_derivative_score, scan.compute_local_fft_hf_score):
            a = fn(field, spacing=(g.dx,g.dy))
            b = fn(field.T, spacing=(g.dy,g.dx))
            np.testing.assert_allclose(a, b.T, atol=1.e-9)
        u, v = g.to_unit(x,y)
        val = np.cos(2*np.pi*5*u)+np.sin(2*np.pi*4*v)
        d4 = scan.compute_4th_derivative_score
        self.assertFalse(np.allclose(d4(val), d4(val, spacing=(g.dx,g.dy))))

    def test_physical_interpolation_and_image(self):
        g = scan.ScanGrid((65,97), (-3,5), (11,15))
        target = g.output_grid((17,53))
        field = lambda x,y: x+.5*y+1j*(x-3*y)
        axes = (np.arange(0,65,8),np.arange(0,97,8))
        samples = field(g.x[axes[1]][None,:], g.y[axes[0]][:,None])
        ref = field(target.x[None,:], target.y[:,None])
        for backend in ("make_interp_spline", "RectBivariateSpline"):
            surface = scan._surface(g.unit_axes(axes), samples, 3, cubic_backend=backend)
            np.testing.assert_allclose(surface(target.shape), ref)
        fig, ax = scan.plt.subplots()
        try:
            im = target.imshow(ax, ref.real)
            left, right, bottom, top = im.get_extent()
            np.testing.assert_allclose([left+target.dx/2,right-target.dx/2,top+target.dy/2,bottom-target.dy/2],
                                       [-3,5,11,15])
            self.assertEqual(ax.get_aspect(), 1)
            fig.canvas.draw()
            np.testing.assert_allclose(ax.get_xlim(), target.x_range)
            np.testing.assert_allclose(ax.get_ylim(), target.y_range[::-1])
            box = ax.get_window_extent()
            self.assertAlmostEqual(box.width/box.height, target.lengths[0]/target.lengths[1])
        finally:
            scan.plt.close(fig)

    def test_sensor_route_validation_and_npz(self):
        def field(x, y):
            return np.exp(1j*(x-y)) * (1+.01*x*y)
        for model in (1,2):
            calls = []
            def sensor(x,y):
                calls.append((x,y))
                return field(x,y)
            args = dict(x_range=(-2,0), y_range=(10,11), f_prior=2.5, scan_order=1,
                        scan_mode=0, option=101, value_type="complex", regression_model=model,
                        functions={101:dict(measure=sensor,truth=field)}, compare_refit=False, verbose=False)
            report = scan.run_configured(**args)
            a, b = [report["experiments"][m][2][2][model][101] for m in (1,2)]
            self.assertEqual(b["grid"].shape, (101,201))
            self.assertEqual(len(calls), b["n_measured"])
            np.testing.assert_allclose(calls, b["coords_xy"])
            np.testing.assert_array_equal(a["coords"], b["coords"])
            np.testing.assert_allclose(a["accelerated_k10"], b["accelerated_k10"])
            self.assertNotIn("ground_truth", b)
            t = a["prediction_grid_k10"]
            np.testing.assert_allclose(a["ground_truth_k10"], field(t.x[None,:], t.y[:,None]))
            expected = scan.compute_4th_derivative_score(a["accelerated_final"],spacing=(a["grid"].dx,a["grid"].dy))
            np.testing.assert_allclose(a["last_stats"]["complexity_map"], expected)
            with tempfile.TemporaryDirectory() as folder:
                file = Path(folder)/"scan.npz"
                scan._save_arrays(b, file)
                with np.load(file) as saved:
                    np.testing.assert_allclose(saved["coords_xy"], calls)
                    np.testing.assert_allclose(saved["coords_uv"], (saved["coords_xy"]-[-2,10])/[2,1])
                    np.testing.assert_array_equal(saved["regression_origin_xy"], [-2, 10])
                    np.testing.assert_array_equal(saved["regression_scale_xy"], [2, 2])
                    np.testing.assert_allclose(b["model"].features.inverse_xy(saved["coords_regression_xy"]), calls)
                    np.testing.assert_array_equal(saved["x_k10"], t.x)
                    np.testing.assert_array_equal(saved["y_k10"], t.y)

    def test_rectangular_benchmark(self):
        with patch.multiple(scan, X_RANGE=(-.5,1.5), Y_RANGE=(0,1)):
            for case, kind in [(11,"real"),(12,"complex")]:
                rows, history = scan.joint_benchmark_pair(case, kind)
                for row in rows:
                    self.assertEqual(row["nx"], 2*row["ny"]-1)
                    self.assertTrue(row["strict_pass"])
                    self.assertEqual(row["budget_excess"],0)
                self.assertTrue(all(h["working_nx"]>h["working_ny"] for h in history))
            row, = scan.noise_benchmark(9,trials=1)
            self.assertGreater(row["N"],0)

    def test_regression_transforms_are_shared_and_fit_only_on_training_points(self):
        self.assertEqual(scan.REGRESSION_SCALING, "isotropic")
        rc = np.array([[2, 2], [3, 4], [4, 8], [7, 12], [8, 8], [11, 21], [21, 3]])
        query = np.array([[0., 0.], [4.5, 2.25], [32., 48.]])
        for method in ("minmax", "standard", "isotropic"):
            g = scan.ScanGrid((33, 49), (-17., -1.), (10., 19.), regression_scaling=method)
            offsets = g.offsets(rc)
            if method == "minmax":
                expected = g.unit_rc(query)
            elif method == "standard":
                expected = (g.offsets(query) - offsets.mean(0)) / offsets.std(0)
            else:
                expected = g.offsets(query) / 16.
            for m in (1, 2):
                model = scan._new_ensemble(g, dict(selected=0), m, 4, scan.RBF_MEMBERS)
                model.fit(rc, np.sin(rc[:, 0]))
                np.testing.assert_allclose(model.features.transform(query), expected)
                xy = g.xy(rc)
                features_xy = model.features.transform_xy(xy)
                np.testing.assert_allclose(features_xy, model.features.transform(rc)[:, ::-1], atol=1.e-13)
                np.testing.assert_allclose(model.features.inverse_xy(features_xy), xy, atol=1.e-13)
                train = model.models[0]["tree"].data if m == 1 else model.coords
                np.testing.assert_allclose(train, model.features.transform(rc))
                mu, _, distance = model.predict_points(query)
                np.testing.assert_allclose(mu[1:], model.predict_points(query[1:])[0])
                np.testing.assert_allclose(distance, cdist(g.offsets(query), offsets).min(axis=1))
                np.testing.assert_allclose(model.features.transform(query), expected)
            self.assertEqual(g.output_grid((6, 11)).regression_scaling, method)

    def test_standard_constant_axis_and_invalid_setting(self):
        rc = np.array([[2, 3], [2, 5], [2, 8]])
        g = scan.ScanGrid((5, 9), (10., 14.), (20., 26.), regression_scaling="standard")
        transform = scan.RegressionCoordinates(g, rc)
        self.assertEqual(transform.scale[0], 1.)
        np.testing.assert_array_equal(transform.transform(rc)[:, 0], 0.)
        np.testing.assert_allclose(transform.transform(rc)[:, 1].std(), 1.)
        calls = []
        for invalid in ("unknown", "", 0, True, ["minmax"]):
            with self.assertRaisesRegex(ValueError, "REGRESSION_SCALING"):
                scan.run_configured(option=13, scan_mode=2, regression_scaling=invalid,
                                    device_function=lambda x,y: calls.append((x,y)))
        self.assertEqual(calls, [])

    def test_isotropic_geometry_and_units(self):
        for lx, ly in ((16., 9.), (4., 6.)):
            transformed = []
            for factor in (1., .001, 1000.):
                g = scan.ScanGrid((91, 161), (0., lx*factor), (0., ly*factor), regression_scaling="isotropic")
                rc = np.array([[0, 0], [9, 16], [90, 160]])
                feat = scan.RegressionCoordinates(g, rc).transform(rc)
                np.testing.assert_allclose(feat[-1], np.array([ly,lx]) / max(lx,ly))
                np.testing.assert_allclose(cdist(feat, feat)*max(g.lengths), cdist(g.xy(rc),g.xy(rc)))
                transformed.append(feat)
            np.testing.assert_allclose(transformed[0], transformed[1])
            np.testing.assert_allclose(transformed[0], transformed[2])

    def test_scaled_rbf_patches_and_phase_on_rectangular_grids(self):
        rng = np.random.default_rng(515)
        for method in ("minmax", "standard", "isotropic"):
            g = scan.ScanGrid((80, 117), (-2., 2.), (10., 16.), regression_scaling=method)
            rc = np.column_stack(np.unravel_index(rng.choice(g.ny*g.nx, 1240, replace=False), g.shape))
            model = scan._new_ensemble(g, dict(selected=1, parameters=[.5,-2.]), 2, 5, scan.RBF_MEMBERS)
            model.fit(rc, np.exp(.03j*rc[:, 1])*np.sin(.2*rc[:, 0]))
            self.assertGreater(len(model.patches), 1)
            shape = (39, 52)
            selected = np.array([[0,0], [11,23], [21,25], [28,0], [38,51]])
            points = selected/(np.asarray(shape)-1)*g.intervals
            direct = model.predict_points(points, return_members=True)
            maps = model.predict_grid(shape, full=True, return_members=True)
            for field, ref in zip(maps, direct):
                np.testing.assert_allclose(field[...,selected[:,0],selected[:,1]], ref, atol=1e-8)

    def test_configured_scaling_and_saved_coordinates(self):
        def field(x, y):
            return (1 + .03*x) * np.exp(1j*(x - .25*y))

        for method in ("minmax", "standard", "isotropic"):
            with tempfile.TemporaryDirectory() as folder:
                result = scan.run_configured(option=13, scan_mode=0, shape=(81, 121),
                    x_range=(-2.,1.), y_range=(10.,12.), custom_function=field, value_type="complex",
                    regression_model=0, regression_scaling=method, compare_refit=True,
                    data_dir=folder, verbose=False)
                for section in ("comparison", "stage_log", "progress", "refit_comparison"):
                    self.assertEqual({r["regression_scaling"] for r in result[section]}, {method})
                self.assertEqual(len(result["mode_checks"]), 2)
                for row in result["mode_checks"]:
                    for k in ("same_stages", "same_coordinates", "same_prediction"):
                        self.assertTrue(row[k])
                files = list(Path(folder).glob("*.npz"))
                self.assertEqual(len(files), 4)
                for path in files:
                    with np.load(path, allow_pickle=False) as data:
                        self.assertEqual(data["regression_scaling"].item(), method)
                        offsets = data["coords_xy"] - [-2, 10]
                        expected = (offsets-data["regression_shift_xy"])/data["regression_scale_xy"]
                        np.testing.assert_allclose(data["coords_regression_xy"], expected, atol=1e-12)
                        np.testing.assert_allclose(data["coords_uv"], offsets/[3,2], atol=1e-12)
        self.assertEqual(scan.REGRESSION_SCALING, "isotropic")

    def test_default_scaling_across_pilot_prediction_and_refit(self):
        for xr, yr, shape in [((-7.,9.), (10.,19.), (91,161)), ((-2.,2.), (3.,9.), (121,81))]:
            g = scan.ScanGrid(shape, xr, yr)
            c = np.array([[0,0], [10,0], [0,10], [10,10], [20,20], [40,40]])
            full = np.vstack((c, [[shape[0]-1, shape[1]-1], [shape[0]-1, 0]]))
            for model_id in (1, 2):
                reg = scan._new_ensemble(g, dict(selected=0), model_id, 8, scan.RBF_MEMBERS)
                for stage, points in enumerate((c, full), start=1):
                    reg.fit(points, np.cos(points[:, 0]/10), stage=stage)
                    self.assertEqual(reg.features.method, "isotropic")
                    expected = g.offsets(full)/max(g.lengths)
                    np.testing.assert_allclose(reg.features.transform(full), expected)
                    self.assertAlmostEqual(expected[1,0], expected[2,1])
                    out = reg.predict_points(np.array([[13., 9.], [15., 6.]]))
                    self.assertTrue(np.isfinite(out[0]).all())
                    np.testing.assert_allclose(reg.features.transform(full), expected)

    def test_square_keeps_the_original_metric(self):
        g = scan.ScanGrid((37, 59), (-8., 2.), (5., 15.))
        points = np.array([[0,0], [1,2], [10,20], [36,58]])
        for model_id in (1, 2):
            models = []
            for method in (None, "minmax"):
                grid = scan.ScanGrid(g.shape, g.x_range, g.y_range, regression_scaling=method)
                reg = scan._new_ensemble(grid, dict(selected=0), model_id, 4, scan.RBF_MEMBERS)
                reg.fit(points, np.arange(4.))
                np.testing.assert_array_equal(reg.features.transform(points), grid.unit_rc(points))
                models.append(reg.predict_points(np.array([[7., 3.], [10., 3.]]))[0])
            np.testing.assert_allclose(*models, atol=1.e-12)

    def test_multibatch_complex_knn_map(self):
        g = scan.ScanGrid((161, 241), (-3., 3.), (20., 24.))
        points = scan._mesh(np.arange(0, 161, 20), np.arange(0, 241, 20))
        model = scan._new_ensemble(g, dict(selected=1, parameters=[1., -.5]), 1, 20, scan.RBF_MEMBERS)
        model.fit(points, np.exp(.01j*points[:, 1]))
        flat = np.array([0, 1, 32767, 32768, 32769, g.nx*g.ny-1])
        coords = np.column_stack(np.divmod(flat, g.nx))
        direct = model.predict_points(coords, return_members=True)
        maps = model.predict_full_map(g.shape, return_members=True)
        for field, values in zip(maps, direct):
            np.testing.assert_allclose(field[..., coords[:, 0], coords[:, 1]], values, atol=1.e-13)

    def test_notebook_functions(self):
        path = Path(scan.__file__)
        notebook = json.loads(path.with_suffix(".ipynb").read_text())
        def definitions(src):
            return {n.name: ast.dump(n) for n in ast.parse(src).body
                    if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        inputs = ast.parse("".join(notebook["cells"][1]["source"]))
        scaling = next(n for n in inputs.body if isinstance(n, ast.Assign)
                       and getattr(n.targets[0], "id", "") == "REGRESSION_SCALING")
        self.assertEqual(ast.literal_eval(scaling.value), scan.REGRESSION_SCALING)
        expected = definitions(path.read_text())
        expected.pop("main")
        actual = {}
        for c in notebook["cells"]:
            if c["cell_type"]=="code":
                actual.update(definitions("".join(c["source"])))
        self.assertEqual({k:actual[k] for k in expected},expected)


if __name__ == "__main__":
    unittest.main()
